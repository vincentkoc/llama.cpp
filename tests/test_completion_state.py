"""Exercise prompt-cache reuse, extension and final save failures."""
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def limit_file_size():
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, hard))


def main(binary, model):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "session.bin"
        failed = Path(tmp) / "limited.bin"
        cmd = [binary, "-m", model, "-n", "3", "-ngl", "0",
               "-c", "128", "-t", "1", "--no-warmup", "--temp", "0", "--prompt-cache"]

        def run(cache, *args, limited=False, prompt="Once upon a time"):
            return subprocess.run([*cmd, str(cache), "-p", prompt, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, preexec_fn=limit_file_size if limited else None, timeout=60)

        initial = run(path)
        if initial.returncode or path.stat().st_size == 0:
            raise RuntimeError(initial.stdout[-2000:])
        shutil.copyfile(path, failed)
        longer = "Once upon a time there was a fox"
        extended = Path(tmp) / "extended.bin"
        shutil.copyfile(path, extended)
        readonly = run(extended, "--prompt-cache-ro", prompt=longer)
        if readonly.returncode or extended.read_bytes() != path.read_bytes():
            raise RuntimeError(readonly.stdout[-2000:])
        update = run(extended, prompt=longer)
        if update.returncode:
            raise RuntimeError(update.stdout[-2000:])
        restored = run(extended, "--prompt-cache-ro", prompt=longer)
        if restored.returncode or b"session file has exact match for prompt!" not in restored.stdout:
            raise RuntimeError(restored.stdout[-2000:])

        saved = run(path, "--prompt-cache-all")
        if saved.returncode or b"saved final session" not in saved.stdout:
            raise RuntimeError(saved.stdout[-2000:])
        result = run(failed, "--prompt-cache-all", limited=True)
        if (b"saving final output to session file" not in result.stdout or
                result.returncode != 1 or b"saved final session" in result.stdout):
            raise RuntimeError(result.stdout[-2000:])


if __name__ == "__main__":
    main(*sys.argv[1:])
