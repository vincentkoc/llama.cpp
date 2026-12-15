"""Check that llama-results reports whether it saved a usable result."""
from pathlib import Path
import subprocess
import sys
import tempfile


def check(binary, model, work):
    cmd = [binary, "--offline", "-m", model, "-ngl", "0", "-t", "1", "-c", "64", "-p", "hello world", "--output"]
    result = work / "results.gguf"
    subprocess.run([*cmd, result], check=True, timeout=60)
    subprocess.run([*cmd, result, "--check"], check=True, timeout=60)

    missing = work / "missing" / "results.gguf"
    failure = subprocess.run([*cmd, missing], timeout=60)
    if failure.returncode != 1 or missing.exists():
        raise AssertionError(f"failed save returned {failure.returncode}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(*sys.argv[1:], Path(directory))
