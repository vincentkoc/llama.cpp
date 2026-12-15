"""Check that the tokenizer evaluates each row when an input occurs twice."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    binary, model = map(Path, sys.argv[1:])
    separator = b"\n__ggml_vocab_test__\n"
    text, tokens = b" ", b"259"
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "repeat.gguf"
        shutil.copyfile(model, fixture)
        Path(str(fixture) + ".inp").write_bytes(separator.join([text, text]))
        for expected, status in [([tokens, tokens], 0), ([b"", tokens], 3), ([tokens, b""], 3)]:
            Path(str(fixture) + ".out").write_bytes(b"\n".join(expected) + b"\n")
            result = subprocess.run([binary, fixture], capture_output=True)
            if result.returncode != status:
                raise AssertionError((expected, status, result.returncode, result.stderr[-1500:]))


if __name__ == "__main__":
    main()
