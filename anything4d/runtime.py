"""Device selection and precision for the inference entry points."""
import torch


def resolve_device(device="auto"):
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Run with an arm64 PyTorch build and access to the Metal GPU.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the current PyTorch process.")
    return device


def empty_cache(device):
    device_type = torch.device(device).type
    if device_type == "cuda":
        torch.cuda.empty_cache()
    elif device_type == "mps":
        torch.mps.empty_cache()


def inference_autocast(device, dtype):
    return torch.autocast(torch.device(device).type, dtype=dtype,
                          enabled=dtype in (torch.float16, torch.bfloat16))
