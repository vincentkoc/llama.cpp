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

    # Keep the physical microbatch fixed and split the three-token prompt across logical batches.
    cpu = [*cmd, result, "--device", "none", "-ub", "2"]
    subprocess.run([*cpu, "-b", "8"], check=True, timeout=60)
    single = result.read_bytes()
    subprocess.run([*cpu, "-b", "2", "--check"], check=True, timeout=60)
    subprocess.run([*cpu, "-b", "2"], check=True, timeout=60)
    if result.read_bytes() != single:
        raise AssertionError("batch split changed saved token or logit rows")
    subprocess.run([*cpu, "-b", "8", "--check"], check=True, timeout=60)

    noncausal = [binary, "--offline", "-m", model, "--device", "none", "-t", "1", "-c", "64",
                 "-p", "hello world", "--override-kv", "llama.attention.causal=bool:false",
                 "--output", work / "noncausal.gguf", "-b", "8"]
    short = subprocess.run([*noncausal, "-ub", "2"], capture_output=True, timeout=60)
    if short.returncode != 1 or b"entire prompt" not in short.stderr or (work / "noncausal.gguf").exists():
        raise AssertionError("split noncausal prompt was not rejected before save")
    subprocess.run([*noncausal, "-ub", "8"], check=True, timeout=60)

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
