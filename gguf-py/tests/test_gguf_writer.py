import numpy as np
import pytest

from gguf import GGUFReader, GGUFWriter


@pytest.mark.parametrize("alignment", [16, 256])
def test_shard_alignment(tmp_path, alignment):
    path = tmp_path / "model.gguf"
    writer = GGUFWriter(path, "llama", split_max_tensors=2)
    writer.add_custom_alignment(alignment)
    for i in range(4):
        writer.add_tensor(f"tensor{i}", np.array([i + 1], dtype=np.int8))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    shards = writer.format_shard_names(path)
    assert len(shards) == 2
    for i, shard in enumerate(shards):
        reader = GGUFReader(shard)
        assert reader.alignment == alignment
        assert [t.data.tolist() for t in reader.tensors] == [[2 * i + 1], [2 * i + 2]]
