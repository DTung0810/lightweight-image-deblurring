"""Training entry points. Importing the engine does not configure CUDA."""

__all__ = ["start_training", "resume_training"]


def __getattr__(name):
    if name in __all__:
        from deblur.engine import trainer

        return getattr(trainer, name)
    raise AttributeError(name)
