# Attention backend

`triton_fused_rpb@2` uses FP32 Triton 3.4.0 from the existing Torch CUDA lock on the server. It reads the packed NHWC Q/K/V projection and writes the channels-last output directly. It computes the nine neighborhood scores, adds trainable RPB and reduces the softmax-weighted values within each query tile. It saves the packed projection, output and nine probabilities per query for backward. Each key/value gradient has one writer. A separate fixed-order reduction computes the RPB gradient from the score gradients.

The CUDA path preserves local/dilated sampling, same-residue boundary windows, trainable 5×5 RPB and small-map padding before QKV. It uses no activation checkpoint around the fused attention. CUDA releases unused allocator cache at evaluation boundaries. The fingerprint records the kernel and wrapper hashes, allocator policy and numerical configuration.

G1 verifies fused-versus-reference forward and gradients, dilation boundaries, small maps, determinism and an Adam update. G2–G4 measure training and native inference on the server. The pilot and G5–G6 cover strict resume and checkpoint recovery.

The machine-local convolution policy can select pinned cuDNN 9.10.2 engine plans or the FP32 Winograd F(2×2, 3×3) ResBlock implementation for training. The cuDNN plan file records the owning GPU UUID and cuDNN version. Plans with Tensor Core, down-conversion, reduced-reduction-precision or nondeterministic numerical notes are excluded. Deterministic Winograd uses FP32 transforms, GEMMs and a fixed reduction of weight-gradient partials. The DMFN pointwise option uses the existing 1×1 weights with FP32 linear operations. The execution fingerprint covers the effective settings and each selected plan.
