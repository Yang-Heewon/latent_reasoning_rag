#!/usr/bin/env python3
import importlib
import platform


REQUIRED = [
    "torch",
    "numpy",
    "tqdm",
    "transformers",
    "sentence_transformers",
    "datasets",
    "einops",
    "pydantic",
    "gdown",
    "wandb",
]


def main() -> None:
    print(f"python={platform.python_version()}")
    missing = []
    for name in REQUIRED:
        try:
            mod = importlib.import_module(name)
        except Exception as exc:
            missing.append((name, str(exc)))
            continue
        version = getattr(mod, "__version__", "unknown")
        print(f"{name}={version}")

    if missing:
        print("\nMissing or broken packages:")
        for name, err in missing:
            print(f"- {name}: {err}")
        raise SystemExit(1)

    import torch

    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
