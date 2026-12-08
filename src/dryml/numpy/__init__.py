"""NumPy dtype/spec adapters, packed ragged values and lazy payload exports.

Adapter registration does not load the Serializable container. Accessing
NumpyArray or repeat_array lazily imports the payload module without allocating
content or reading Store state. repeat_array is a generator factory for whole
read-only array content, not a Dataset class. RaggedTensor is a lightweight
NumPy value; optional tensor frameworks remain behind their own boundaries.
"""

# Check we have the right context
from dryml.core.utils.classes import install_method

from dryml.core.dtype import DType
from dryml.core.tensor_spec import TensorSpec
from dryml.core.backend import Backend

from .dtype import dtype, _dtype_np
from .tensor_spec import as_tensor_spec, _tensor_spec_np
from .ragged import RaggedTensor


def _install() -> None:
    try:
        install_method(DType, "np", _dtype_np)
        install_method(TensorSpec, "np", _tensor_spec_np)
    except RuntimeError:
        # Existing extension hooks do not replace this plugin's runtime detector.
        pass

    from dryml.core.backend import backend_testers, backend_existence_testers
    from dryml.core.utils.types import is_numpy
    backend_testers[Backend.numpy] = lambda value: is_numpy(value) or isinstance(value, RaggedTensor)
    backend_existence_testers[Backend.numpy] = lambda: True


_install()


def __getattr__(name):
    """Resolve payload exports lazily; unknown names raise AttributeError."""
    if name == "NumpyArray":
        from .array import NumpyArray
        globals()[name] = NumpyArray
        return NumpyArray
    if name == "repeat_array":
        from .array import repeat_array
        globals()[name] = repeat_array
        return repeat_array
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """List declared exports without importing the payload container."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "dtype", "as_tensor_spec", "NumpyArray", "repeat_array", "RaggedTensor",
]
