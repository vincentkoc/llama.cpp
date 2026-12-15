"""Check that llama-results reports whether it saved a usable result."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def check(binary, model, layout, work):
    cmd = [binary, "--offline", "-m", model, "-ngl", "0", "-t", "1", "-c", "64", "-p", "hello world", "--output"]
    result = work / "results.gguf"
    subprocess.run([*cmd, result], check=True, timeout=60)
    subprocess.run([layout, model, result], check=True, timeout=60)
    subprocess.run([*cmd, result, "--check"], check=True, timeout=60)

    # The last alignment block contains F32 logits from the stories15M fixture.
    for value in (float("nan"), float("inf"), 2.0**100):
        with result.open("r+b") as output:
            output.seek(-32, 2)
            output.write(struct.pack("=8f", *([value] * 8)))
        comparison = subprocess.run([*cmd, result, "--check"], capture_output=True, timeout=60)
        if comparison.returncode != 1 or b"FAIL" not in comparison.stdout:
            raise AssertionError(f"unexpected comparison for {value}: {comparison.returncode}")

    missing = work / "missing" / "results.gguf"
    failure = subprocess.run([*cmd, missing], timeout=60)
    if failure.returncode != 1 or missing.exists():
        raise AssertionError(f"failed save returned {failure.returncode}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(*sys.argv[1:], Path(directory))
