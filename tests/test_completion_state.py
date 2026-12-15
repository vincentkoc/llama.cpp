"""Exercise prompt-cache reuse, extension and final save failures."""
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def limit_file_size(size):
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))


def main(binary, model):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "session.bin"
        failed = Path(tmp) / "limited.bin"
        cmd = [binary, "-m", model, "-n", "3", "-ngl", "0",
               "-c", "128", "-t", "1", "--no-warmup", "--temp", "0", "--prompt-cache"]

        def run(cache, *args, quota=None, atomic_save=False, prompt="Once upon a time"):
            return subprocess.run([*cmd, str(cache), "-p", prompt, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, env={**os.environ, "LLAMA_PROMPT_CACHE_ATOMIC": "1" if atomic_save else "0"},
                                  preexec_fn=(lambda: limit_file_size(quota)) if quota is not None else None, timeout=60)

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

        atomic = Path(tmp) / "atomic.bin"
        linked = Path(tmp) / "original.bin"
        shutil.copyfile(path, atomic)
        os.link(atomic, linked)
        original = atomic.read_bytes()
        for args, prompt in [([], longer), (["--prompt-cache-all"], "Once upon a time")]:
            result = run(atomic, *args, quota=12, atomic_save=True, prompt=prompt)
            if (result.returncode != 1 or b"error saving session file" not in result.stdout
                    or (b"saving final output to session file" in result.stdout) != bool(args)
                    or atomic.read_bytes() != original or not os.path.samefile(atomic, linked)
                    or list(Path(tmp).glob(".llama-cache-*"))):
                raise RuntimeError(result.stdout[-2000:])
            reopened = run(atomic, "--prompt-cache-ro")
            if reopened.returncode or b"session file has exact match for prompt!" not in reopened.stdout:
                raise RuntimeError(reopened.stdout[-2000:])
        update = run(atomic, atomic_save=True, prompt=longer)
        if (update.returncode or atomic.stat().st_mode & 0o777 != 0o600 or os.path.samefile(atomic, linked)
                or linked.read_bytes() != original or list(Path(tmp).glob(".llama-cache-*"))):
            raise RuntimeError(update.stdout[-2000:])
        restored = run(atomic, "--prompt-cache-ro", prompt=longer)
        if restored.returncode or b"session file has exact match for prompt!" not in restored.stdout:
            raise RuntimeError(restored.stdout[-2000:])

        saved = run(path, "--prompt-cache-all")
        if saved.returncode or b"saved final session" not in saved.stdout:
            raise RuntimeError(saved.stdout[-2000:])
        result = run(failed, "--prompt-cache-all", quota=0)
        if (b"saving final output to session file" not in result.stdout or
                result.returncode != 1 or b"saved final session" in result.stdout):
            raise RuntimeError(result.stdout[-2000:])


if __name__ == "__main__":
    main(*sys.argv[1:])
