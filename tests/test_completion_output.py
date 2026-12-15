"""Check the completion entry point with a delayed stdout reader."""
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time


def check(binary, model, work):
    cache = work / "session"
    cmd = [binary, "-m", model, "-p", "Once upon a time", "-n", "2", "--temp", "0",
           "-ngl", "0", "-t", "1", "-c", "128", "--no-display-prompt", "--no-warmup",
           "--simple-io", "--prompt-cache", str(cache), "--prompt-cache-all"]
    env = {**os.environ, "LLAMA_PROMPT_CACHE_ATOMIC": "1"}
    reference = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, env=env, check=True, timeout=60)
    suffix = b"\nllama_completion: saving final output to session file '" + os.fsencode(cache) + b"'\n\n\n"
    if not reference.stdout.endswith(suffix) or reference.stdout == suffix:
        raise AssertionError("missing generated text or final save record")
    checkpoint = cache.read_bytes()
    cache.unlink()

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", buffering=0) as reader, os.fdopen(write_fd, "wb", buffering=0) as writer:
        os.set_blocking(write_fd, False)
        padding = 0
        for block in (bytes(4096), bytes(1)):
            try:
                while True:
                    padding += os.write(write_fd, block)
            except BlockingIOError:
                pass
        os.set_blocking(write_fd, True)
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=writer, stderr=subprocess.DEVNULL, env=env)
        writer.close()
        try:
            deadline = time.monotonic() + 60
            while not (cache.exists() and cache.read_bytes() == checkpoint):
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise AssertionError("completion did not install its final checkpoint")
                time.sleep(0.01)
            try:
                proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass
            else:
                raise AssertionError("completion returned before its output could be read")
            output = bytearray()
            deadline = time.monotonic() + 60
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([reader], [], [], left)[0]:
                    raise AssertionError("timed out draining completion output")
                chunk = reader.read(65536)
                if not chunk:
                    break
                output.extend(chunk)
            if proc.wait(timeout=max(0, deadline - time.monotonic())) != 0 or output != bytes(padding) + reference.stdout:
                raise AssertionError("completion output differs with a delayed reader")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(*sys.argv[1:], Path(tmp))
