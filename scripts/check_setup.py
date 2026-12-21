import json
import platform
import sys

import torch
import torchvision


def main():
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
    }
    if torch.cuda.is_available():
        x = torch.randn(512, 512, device="cuda")
        result = (x @ x).mean().item()
        report["cuda_smoke_result"] = result
        report["cuda_smoke_passed"] = bool(result == result)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not torch.cuda.is_available():
        print("WARNING: CPU-only execution is possible for checks, but CUDA is recommended for training.")


if __name__ == "__main__":
    main()
