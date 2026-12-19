"""Pinned cuDNN Backend plans for FP32 dense 3×3 convolution."""

import ctypes as ct
from contextlib import ExitStack, contextmanager
from enum import IntEnum
from functools import lru_cache
from importlib.metadata import distribution
from threading import local

import torch


# Enums used by the cuDNN 9.10.2 C ABI in the locked nvidia-cudnn-cu12 wheel.
class Desc(IntEnum):
    CONVOLUTION = 1
    ENGINE = 2
    ENGINE_CONFIG = 3
    HEURISTICS = 4
    PLAN = 5
    KNOB = 7
    FORWARD = 10
    FILTER_GRAD = 11
    DATA_GRAD = 12
    GRAPH = 15
    PACK = 16
    TENSOR = 17


class Attr(IntEnum):
    CONV_TYPE = 100
    CONV_MODE = 101
    DILATION = 102
    STRIDE = 103
    POST_PAD = 104
    PRE_PAD = 105
    SPATIAL_DIMS = 106
    HEUR_MODE = 200
    HEUR_GRAPH = 201
    HEUR_RESULTS = 202
    CONFIG_ENGINE = 300
    CONFIG_KNOBS = 302
    PLAN_HANDLE = 400
    PLAN_CONFIG = 401
    PLAN_WORKSPACE = 402
    KNOB_TYPE = 600
    KNOB_VALUE = 601
    GRAPH_HANDLE = 800
    GRAPH_OPS = 801
    TENSOR_ALIGN = 900
    TENSOR_TYPE = 901
    TENSOR_DIMS = 902
    TENSOR_STRIDES = 903
    TENSOR_UID = 906
    PACK_UIDS = 1000
    PACK_POINTERS = 1001
    PACK_WORKSPACE = 1003
    ENGINE_GRAPH = 1300
    ENGINE_INDEX = 1301
    ENGINE_NOTES = 1303


class Type(IntEnum):
    HANDLE = 0
    DATA_TYPE = 1
    INT64 = 3
    FLOAT = 4
    POINTER = 6
    CONV_MODE = 7
    HEUR_MODE = 8
    KNOB_TYPE = 9
    NUMERICAL_NOTE = 11
    DESCRIPTOR = 15


_PTR = ct.c_void_p
_I64 = ct.c_int64
_INT = ct.c_int
_TYPES = {
    Type.HANDLE: _PTR,
    Type.DESCRIPTOR: _PTR,
    Type.POINTER: _PTR,
    Type.INT64: _I64,
    Type.FLOAT: ct.c_float,
}
_OPERATIONS = {
    # Descriptor, followed by alpha, beta, conv, weight, input and output attrs.
    "forward": (Desc.FORWARD, (700, 701, 702, 703, 704, 705)),
    "data_grad": (Desc.DATA_GRAD, (706, 707, 708, 709, 710, 711)),
    "filter_grad": (Desc.FILTER_GRAD, (712, 713, 714, 715, 716, 717)),
}
# TENSOR_CORE, DOWN_CONVERT_INPUTS, REDUCED_PRECISION_REDUCTION, NONDETERMINISTIC.
_EXCLUDED_NUMERICAL_NOTES = frozenset((0, 1, 2, 4))
_TYPES_BY_TARGET = {"forward": 2, "data_grad": 0, "filter_grad": 1}
_SESSIONS = local()


class CudnnError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _library():
    path = distribution("nvidia-cudnn-cu12").locate_file(
        "nvidia/cudnn/lib/libcudnn.so.9"
    )
    library = ct.CDLL(str(path))
    signatures = {
        "cudnnCreate": (_INT, (ct.POINTER(_PTR),)),
        "cudnnDestroy": (_INT, (_PTR,)),
        "cudnnSetStream": (_INT, (_PTR, _PTR)),
        "cudnnGetVersion": (ct.c_size_t, ()),
        "cudnnGetErrorString": (ct.c_char_p, (_INT,)),
        "cudnnBackendCreateDescriptor": (_INT, (_INT, ct.POINTER(_PTR))),
        "cudnnBackendDestroyDescriptor": (_INT, (_PTR,)),
        "cudnnBackendFinalize": (_INT, (_PTR,)),
        "cudnnBackendSetAttribute": (_INT, (_PTR, _INT, _INT, _I64, _PTR)),
        "cudnnBackendGetAttribute": (
            _INT,
            (_PTR, _INT, _INT, _I64, ct.POINTER(_I64), _PTR),
        ),
        "cudnnBackendExecute": (_INT, (_PTR, _PTR, _PTR)),
    }
    for name, (restype, argtypes) in signatures.items():
        fun = getattr(library, name)
        fun.restype, fun.argtypes = restype, argtypes
    if library.cudnnGetVersion() != 91002:
        raise CudnnError("Pinned convolution plans require cuDNN 9.10.2")
    return library


def _call(name, *args):
    library = _library()
    status = getattr(library, name)(*args)
    if status:
        reason = library.cudnnGetErrorString(status).decode()
        raise CudnnError(f"{name}: {reason} ({status})")


@contextmanager
def _descriptor(kind):
    value = _PTR()
    _call("cudnnBackendCreateDescriptor", kind, ct.byref(value))
    try:
        yield value
    finally:
        _call("cudnnBackendDestroyDescriptor", value)


def _set(desc, attr, value_type, *values):
    array = (_TYPES.get(value_type, _INT) * len(values))(*values)
    _call("cudnnBackendSetAttribute", desc, attr, value_type, len(values), array)


def _get(desc, attr, value_type, capacity=0, destinations=None):
    count = _I64()
    if destinations is None:
        values = (_TYPES.get(value_type, _INT) * capacity)()
    else:
        capacity = len(destinations)
        values = (_PTR * capacity)(*destinations)
    _call(
        "cudnnBackendGetAttribute",
        desc,
        attr,
        value_type,
        capacity,
        ct.byref(count),
        values if capacity else None,
    )
    return count.value if not capacity else list(values[: count.value])


def _one(desc, attr, value_type):
    (result,) = _get(desc, attr, value_type, 1)
    return result


def _finalize(desc):
    _call("cudnnBackendFinalize", desc)
    return desc


def _channels_last(shape):
    _, c, h, w = shape
    return h * w * c, 1, w * c, c


def _tensor(stack, uid, shape):
    tensor = stack.enter_context(_descriptor(Desc.TENSOR))
    _set(tensor, Attr.TENSOR_UID, Type.INT64, uid)
    _set(tensor, Attr.TENSOR_ALIGN, Type.INT64, 16)
    _set(tensor, Attr.TENSOR_TYPE, Type.DATA_TYPE, 0)  # CUDNN_DATA_FLOAT
    _set(tensor, Attr.TENSOR_DIMS, Type.INT64, *shape)
    _set(tensor, Attr.TENSOR_STRIDES, Type.INT64, *_channels_last(shape))
    return _finalize(tensor)


def _graph(stack, handle, shape, direction):
    channels = shape[1]
    x, w, y = (
        _tensor(stack, uid, dims)
        for uid, dims in enumerate((shape, (channels, channels, 3, 3), shape), start=1)
    )
    conv = stack.enter_context(_descriptor(Desc.CONVOLUTION))
    _set(conv, Attr.CONV_TYPE, Type.DATA_TYPE, 0)
    _set(conv, Attr.CONV_MODE, Type.CONV_MODE, 1)  # CUDNN_CROSS_CORRELATION
    _set(conv, Attr.SPATIAL_DIMS, Type.INT64, 2)
    for attr in (Attr.DILATION, Attr.STRIDE, Attr.PRE_PAD, Attr.POST_PAD):
        _set(conv, attr, Type.INT64, 1, 1)
    _finalize(conv)

    kind, (alpha, beta, conv_attr, w_attr, x_attr, y_attr) = _OPERATIONS[direction]
    op = stack.enter_context(_descriptor(kind))
    _set(op, alpha, Type.FLOAT, 1.0)
    _set(op, beta, Type.FLOAT, 0.0)
    for attr, item in ((conv_attr, conv), (w_attr, w), (x_attr, x), (y_attr, y)):
        _set(op, attr, Type.DESCRIPTOR, item)
    _finalize(op)

    graph = stack.enter_context(_descriptor(Desc.GRAPH))
    _set(graph, Attr.GRAPH_HANDLE, Type.HANDLE, handle)
    _set(graph, Attr.GRAPH_OPS, Type.DESCRIPTOR, op)
    return _finalize(graph)


def _float_deterministic(engine):
    notes = _get(engine, Attr.ENGINE_NOTES, Type.NUMERICAL_NOTE, 10)
    return not _EXCLUDED_NUMERICAL_NOTES.intersection(notes)


def _read_spec(stack, config):
    engine = stack.enter_context(_descriptor(Desc.ENGINE))
    _get(config, Attr.CONFIG_ENGINE, Type.DESCRIPTOR, destinations=[engine])
    if not _float_deterministic(engine):
        return None
    index = _one(engine, Attr.ENGINE_INDEX, Type.INT64)
    count = _get(config, Attr.CONFIG_KNOBS, Type.DESCRIPTOR)
    knobs = [stack.enter_context(_descriptor(Desc.KNOB)) for _ in range(count)]
    if knobs:
        _get(config, Attr.CONFIG_KNOBS, Type.DESCRIPTOR, destinations=knobs)
    return {
        "engine": index,
        "knobs": sorted(
            [
                _one(k, Attr.KNOB_TYPE, Type.KNOB_TYPE),
                _one(k, Attr.KNOB_VALUE, Type.INT64),
            ]
            for k in knobs
        ),
    }


class _Session:
    def __init__(self, device):
        self.device = device
        self.handle = _PTR()
        self.plans = {}
        _call("cudnnCreate", ct.byref(self.handle))

    def __del__(self):
        if self.handle:
            # Plans retain their graph/engine descriptors until they are destroyed.
            for _, _, resources in self.plans.values():
                resources.close()
            _library().cudnnDestroy(self.handle)

    def stream(self):
        stream = torch.cuda.current_stream(self.device)
        _call("cudnnSetStream", self.handle, stream.cuda_stream)

    def candidates(self, shape, direction):
        self.stream()
        unique = {}
        for mode in (3, 1, 2):  # A, B, FALLBACK
            with ExitStack() as stack:
                graph = _graph(stack, self.handle, shape, direction)
                heur = stack.enter_context(_descriptor(Desc.HEURISTICS))
                _set(heur, Attr.HEUR_GRAPH, Type.DESCRIPTOR, graph)
                _set(heur, Attr.HEUR_MODE, Type.HEUR_MODE, mode)
                try:
                    _finalize(heur)
                    count = _get(heur, Attr.HEUR_RESULTS, Type.DESCRIPTOR)
                    if not count:
                        continue
                    configs = [
                        stack.enter_context(_descriptor(Desc.ENGINE_CONFIG))
                        for _ in range(count)
                    ]
                    configs = _get(
                        heur, Attr.HEUR_RESULTS, Type.DESCRIPTOR, destinations=configs
                    )
                except CudnnError:
                    continue
                for config in configs:
                    with ExitStack() as config_stack:
                        spec = _read_spec(config_stack, config)
                        if spec is not None:
                            unique[_spec_key(spec)] = spec
        return list(unique.values())

    def plan(self, shape, direction, spec):
        key = shape, direction, _spec_key(spec)
        if key in self.plans:
            plan, size, _ = self.plans[key]
            return plan, size
        self.stream()
        with ExitStack() as stack:
            graph = _graph(stack, self.handle, shape, direction)
            engine = stack.enter_context(_descriptor(Desc.ENGINE))
            _set(engine, Attr.ENGINE_GRAPH, Type.DESCRIPTOR, graph)
            _set(engine, Attr.ENGINE_INDEX, Type.INT64, spec["engine"])
            _finalize(engine)
            if not _float_deterministic(engine):
                raise CudnnError(
                    "The configured plan does not meet deterministic FP32 policy"
                )
            config = stack.enter_context(_descriptor(Desc.ENGINE_CONFIG))
            _set(config, Attr.CONFIG_ENGINE, Type.DESCRIPTOR, engine)
            knobs = []
            for knob_type, value in spec["knobs"]:
                knob = stack.enter_context(_descriptor(Desc.KNOB))
                _set(knob, Attr.KNOB_TYPE, Type.KNOB_TYPE, knob_type)
                _set(knob, Attr.KNOB_VALUE, Type.INT64, value)
                knobs.append(_finalize(knob))
            if knobs:
                _set(config, Attr.CONFIG_KNOBS, Type.DESCRIPTOR, *knobs)
            _finalize(config)
            plan = stack.enter_context(_descriptor(Desc.PLAN))
            _set(plan, Attr.PLAN_HANDLE, Type.HANDLE, self.handle)
            _set(plan, Attr.PLAN_CONFIG, Type.DESCRIPTOR, config)
            _finalize(plan)
            size = _one(plan, Attr.PLAN_WORKSPACE, Type.INT64)
            self.plans[key] = plan, size, stack.pop_all()
            return plan, size


def _spec_key(spec):
    return spec["engine"], tuple(map(tuple, spec["knobs"]))


def _session(device):
    sessions = getattr(_SESSIONS, "devices", None)
    if sessions is None:
        _SESSIONS.devices = sessions = {}
    if device not in sessions:
        sessions[device] = _Session(device)
    return sessions[device]


def candidates(device, shape, direction):
    with torch.cuda.device(device):
        return _session(device).candidates(tuple(shape), direction)


def workspace_size(device, shape, direction, spec):
    with torch.cuda.device(device):
        return _session(device).plan(tuple(shape), direction, spec)[1]


def execute(direction, shape, x, weight, y, spec, workspace_limit):
    shape = tuple(shape)
    target_index = _TYPES_BY_TARGET[direction]
    given = (x, weight, y)
    device = next(t.device for t in given if t is not None)
    shapes = (shape, (shape[1], shape[1], 3, 3), shape)
    tensors = []
    for index, (tensor, dims) in enumerate(zip(given, shapes)):
        if index == target_index:
            if tensor is not None:
                raise ValueError("Expected an unbound cuDNN output")
            tensor = torch.empty(
                dims,
                dtype=torch.float32,
                device=device,
                memory_format=torch.channels_last,
            )
        elif (
            tuple(tensor.shape) != dims
            or tensor.dtype != torch.float32
            or tensor.device != device
        ):
            raise ValueError("Pinned convolution tensor does not match the FP32 plan")
        tensors.append(tensor.contiguous(memory_format=torch.channels_last))
    pointers = [t.data_ptr() for t in tensors]
    if any(pointer % 16 for pointer in pointers):
        raise ValueError("Pinned convolution requires 16-byte aligned tensors")
    with torch.cuda.device(device), _descriptor(Desc.PACK) as pack:
        session = _session(device)
        session.stream()
        plan, size = session.plan(shape, direction, spec)
        if not 0 <= size <= workspace_limit:
            raise CudnnError(
                f"Plan workspace {size} exceeds configured limit {workspace_limit}"
            )
        workspace = (
            torch.empty(size, device=device, dtype=torch.uint8) if size else None
        )
        _set(pack, Attr.PACK_UIDS, Type.INT64, 1, 2, 3)
        _set(pack, Attr.PACK_POINTERS, Type.POINTER, *pointers)
        _set(
            pack, Attr.PACK_WORKSPACE, Type.POINTER, workspace.data_ptr() if size else 0
        )
        _call("cudnnBackendExecute", session.handle, plan, _finalize(pack))
    return tensors[target_index]
