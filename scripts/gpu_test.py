
import os
import sys
import platform
import subprocess
import datetime

LOG = "gpu-diagnostics.txt"

def log(message):
    print(message, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(message + "\n")

def command(cmd):
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30
        )
        log(result.stdout or result.stderr)
        return result.returncode == 0
    except Exception as e:
        log(f"ERROR: {e}")
        return False

def main():
    log("================================")
    log(" COLABACTIONS GPU DIAGNOSTICS")
    log("================================")

    log(f"Date: {datetime.datetime.now()}")
    log(f"Python: {sys.version}")
    log(f"System: {platform.platform()}")

    log("\n[1] NVIDIA GPU")

    gpu_available = command(["nvidia-smi"])

    log("\n[2] CUDA / PyTorch")

    try:
        import torch

        log(f"PyTorch: {torch.__version__}")
        log(f"CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            log(f"GPU: {torch.cuda.get_device_name(0)}")
            log(
                f"Memory: "
                f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
            )

            x = torch.rand(
                (1024, 1024),
                device="cuda"
            )

            y = torch.matmul(x, x)
            torch.cuda.synchronize()

            log("GPU MATRIX TEST: SUCCESS")
            log(f"Result shape: {tuple(y.shape)}")
        else:
            log("No CUDA GPU detected by PyTorch.")

    except ImportError:
        log("PyTorch is not installed.")
        sys.exit(2)

    except Exception as e:
        log(f"PYTORCH ERROR: {e}")
        sys.exit(1)

    log("\n[3] NVIDIA diagnostic")
    if not gpu_available:
        log("nvidia-smi unavailable or no NVIDIA GPU detected.")

    log("\nDIAGNOSTICS COMPLETED")

if __name__ == "__main__":
    main()
