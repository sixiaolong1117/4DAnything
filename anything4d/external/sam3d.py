"""Select the original or portable SAM 3D Objects source before importing it."""
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAM3D_DIR = ROOT / "third_party" / "sam-3d-objects"
PORTABLE_SAM3D_DIR = ROOT / ".sam3d-portable"
_configured_source = None


def configure_sam3d(device=None):
    global _configured_source
    if device is None and _configured_source is not None:
        return

    from anything4d.runtime import resolve_device

    device = resolve_device("auto" if device is None else device)
    portable = device.type != "cuda"
    source = PORTABLE_SAM3D_DIR if portable else SAM3D_DIR
    if source == _configured_source:
        return
    if "sam3d_objects" in sys.modules:
        raise RuntimeError("Select the SAM 3D device before importing its models.")
    if not (source / "sam3d_objects").is_dir():
        instruction = ("python scripts/prepare_apple_silicon.py" if portable
                       else "git submodule update --init --recursive")
        raise RuntimeError(f"SAM 3D Objects source is missing. Run {instruction} first.")

    os.environ.setdefault("LIDRA_SKIP_INIT", "1")
    if portable:
        os.environ["ATTN_BACKEND"] = "sdpa"
        os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
        os.environ["SPARSE_BACKEND"] = "spconv"
    else:
        os.environ.setdefault("ATTN_BACKEND", "xformers")
        os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")
    sys.path.insert(0, str(source))
    try:
        import kaolin.utils.testing  # noqa: F401
    except ImportError:
        _kaolin_stub()
    _configured_source = source


def uses_portable_sam3d():
    return _configured_source == PORTABLE_SAM3D_DIR


def _kaolin_stub():
    """FlexiCubes imports kaolin only for check_tensor; provide it so kaolin need not be installed."""
    import torch

    def check_tensor(tensor, shape=None, dtype=None, device=None, throw=True):
        ok = isinstance(tensor, torch.Tensor)
        if ok and shape is not None:
            ok = len(tensor.shape) == len(shape) and all(s is None or int(s) == int(t) for s, t in zip(shape, tensor.shape))
        if ok and dtype is not None:
            ok = tensor.dtype == dtype
        if ok and device is not None:
            ok = str(tensor.device) == str(device) or tensor.device.type == str(device)
        if not ok and throw:
            raise ValueError(f"tensor should be a tensor of shape {shape}, dtype {dtype}, device {device}")
        return ok

    k, u, t = (types.ModuleType(n) for n in ("kaolin", "kaolin.utils", "kaolin.utils.testing"))
    t.check_tensor, u.testing, k.utils = check_tensor, t, u
    sys.modules.update({"kaolin": k, "kaolin.utils": u, "kaolin.utils.testing": t})
