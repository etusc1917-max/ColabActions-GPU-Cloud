
import sys
import platform
import subprocess
import datetime

def main():
    print("=" * 50)
    print("COLABACTIONS GPU CLOUD")
    print("=" * 50)

    print("Date:", datetime.datetime.now())
    print("System:", platform.platform())
    print("Python:", sys.version)

    print("\n[1] NVIDIA GPU")

    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=30
        )

        print(result.stdout or result.stderr)

    except Exception as error:
        print("NVIDIA diagnostic:", error)

    print("\n[2] PYTORCH")

    try:
        import torch

        print("PyTorch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())

        if not torch.cuda.is_available():
            print("ERROR: No CUDA GPU available.")
            return 2

        print("GPU:", torch.cuda.get_device_name(0))

        memory = (
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3
        )

        print(f"GPU memory: {memory:.2f} GB")

        print("\n[3] GPU COMPUTATION")

        a = torch.rand(
            (2048, 2048),
            device="cuda"
        )

        b = torch.rand(
            (2048, 2048),
            device="cuda"
        )

        result = torch.matmul(a, b)
        torch.cuda.synchronize()

        print("Matrix calculation: SUCCESS")
        print("Output shape:", tuple(result.shape))

        print("\nCOLABACTIONS GPU TEST: SUCCESS")
        return 0

    except Exception as error:
        print("GPU ERROR:", repr(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
