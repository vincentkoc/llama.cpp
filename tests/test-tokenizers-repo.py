"""Exercise the tokenizer corpus runner against a local Git repository."""
import os
from pathlib import Path
import subprocess
import tempfile


SCRIPT = Path(__file__).with_name("test-tokenizers-repo.sh").resolve()


def executable(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


def fixture(repo, name, version):
    model = repo / name
    model.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", ".inp", ".out"):
        Path(str(model) + suffix).write_text(version + suffix)


def commit(repo):
    subprocess.run(["git", "-C", repo, "add", "."], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.org",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "fixtures"], check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "source corpus"
        cache = root / "cached corpus"
        worker = root / "test tokenizer"
        log = root / "calls"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", repo], check=True)
        fixture(repo, "a/lower/bad model.gguf", "bad")
        fixture(repo, "b/good.gguf", "old")
        (repo / "incomplete.gguf").touch()
        commit(repo)

        tools = root / "bin"
        tools.mkdir()
        executable(tools / "uname", 'printf "%s\\n" "$TEST_ARCH"\n')
        executable(tools / "python3", 'test "$3" = big && read -r reply && test "$reply" = YES || exit 2\n'
                                      'printf B >> "$2"\n')
        executable(worker, 'printf "%s:%s:%s:%s\\n" "${1##*/}" "$(cat "$1")" "$(cat "$1.inp")" "$(cat "$1.out")" >> "$CALLS"\n'
                           'case "$1" in */bad\\ model.gguf) exit "$BAD_STATUS";; esac\n')

        def run(bad_status, calls, arch="test"):
            log.write_text("")
            env = {**os.environ, "PATH": str(tools) + os.pathsep + os.environ["PATH"],
                   "CALLS": str(log), "BAD_STATUS": str(bad_status), "TEST_ARCH": arch}
            proc = subprocess.run([SCRIPT, repo, cache, worker], capture_output=True, text=True, env=env)
            if log.read_text().splitlines() != calls:
                raise AssertionError((proc.returncode, log.read_text(), proc.stdout, proc.stderr))
            return proc.returncode

        def expected(version, converted=""):
            return [f"bad model.gguf:bad{converted}:bad.inp:bad.out",
                    f"good.gguf:{version}{converted}:{version}.inp:{version}.out"]

        if run(73, expected("old")) != 73 or run(0, expected("old")) != 0:
            raise AssertionError("unexpected tokenizer exit status")
        for version in ("old", "new"):
            if version == "new":
                fixture(repo, "b/good.gguf", version)
                commit(repo)
            if run(0, expected(version, "B"), "s390x") != 0:
                raise AssertionError("converted corpus run failed")
            if subprocess.check_output(["git", "-C", cache, "status", "--porcelain"]):
                raise AssertionError("conversion changed the cached corpus")

        missing = root / "missing"
        repo.rename(missing)
        if run(0, []) == 0:
            raise AssertionError("continued with a stale checkout")
        missing.rename(repo)
        for sidecar in cache.rglob("*.inp"):
            sidecar.unlink()
        if run(0, []) == 0:
            raise AssertionError("accepted an empty fixture set")


if __name__ == "__main__":
    main()
