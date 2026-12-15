import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def string(value: bytes) -> bytes:
    return struct.pack("=Q", len(value)) + value


def check_alignment(split: Path, root: Path, alignment: int) -> None:
    # Four one-element I8 tensors, with a different byte in each payload.
    values = [b"A", b"B", b"C", b"D"]
    header = b"GGUF" + struct.pack("=IQQ", 3, len(values), 1)
    header += string(b"general.alignment") + struct.pack("=II", 4, alignment)
    for i in range(len(values)):
        header += string(f"tensor{i}".encode()) + struct.pack("=IQIQ", 1, 1, 24, i * alignment)
    payload = b"".join(value.ljust(alignment, b"\x00") for value in values)
    source = root / "source.gguf"
    source.write_bytes(header + bytes(-len(header) % alignment) + payload)
    subprocess.run([split, "--split-max-tensors", "2", source, root / "shard"], check=True)
    first = root / "shard-00001-of-00002.gguf"
    second = root / "shard-00002-of-00002.gguf"
    if not first.read_bytes().endswith(payload[:2 * alignment]):
        raise AssertionError("first shard payload has incorrect alignment")
    if not second.read_bytes().endswith(b"C".ljust(32, b"\x00") + b"D".ljust(32, b"\x00")):
        raise AssertionError("second shard payload has incorrect alignment")
    merged = root / "merged.gguf"
    subprocess.run([split, "--merge", first, merged], check=True)
    if not merged.read_bytes().endswith(payload):
        raise AssertionError("merged payload has incorrect alignment")


if __name__ == "__main__":
    for align in (16, 64):
        with tempfile.TemporaryDirectory() as directory:
            check_alignment(Path(sys.argv[1]).resolve(), Path(directory), align)
