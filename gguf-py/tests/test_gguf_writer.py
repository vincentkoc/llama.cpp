import sys

import numpy as np
import pytest

from gguf import GGUF_DEFAULT_ALIGNMENT, GGUFEndian, GGUFReader, GGUFValueType, GGUFWriter, Keys
from gguf.scripts import gguf_new_metadata


@pytest.mark.parametrize("n_expert", [0, 1, 8])
def test_expert_parameter_count(n_expert):
    writer = GGUFWriter(None, "gpt-oss", split_max_tensors=1)
    writer.add_tensor("blk.0.ffn_down_exps.weight", np.zeros((n_expert, 3, 4), dtype=np.float32))
    writer.add_tensor("blk.0.ffn_down_exps.bias", np.zeros((n_expert, 3), dtype=np.float32))
    writer.add_tensor("output_norm.weight", np.zeros(5, dtype=np.float32))
    assert writer.get_total_parameter_count() == (5 + n_expert * 15, 5, 15 if n_expert else 0, n_expert)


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


@pytest.mark.parametrize("remove_alignment", [False, True])
def test_new_metadata_alignment(tmp_path, monkeypatch, remove_alignment):
    source = tmp_path / "input.gguf"
    target = tmp_path / "output.gguf"
    writer = GGUFWriter(source, "llama")
    writer.add_custom_alignment(64)
    data = [np.array([1, 2, 3, 4], dtype=np.int8), np.array([5, 6, 7, 8], dtype=np.int8)]
    for i, values in enumerate(data):
        writer.add_tensor(f"weight{i}", values)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    args = ["gguf-new-metadata", str(source), str(target), "--force"]
    if remove_alignment:
        args.extend(["--remove-metadata", Keys.General.ALIGNMENT])
    monkeypatch.setattr(sys, "argv", args)
    gguf_new_metadata.main()

    reader = GGUFReader(target)
    alignment = GGUF_DEFAULT_ALIGNMENT if remove_alignment else 64
    assert (Keys.General.ALIGNMENT in reader.fields) == (not remove_alignment)
    assert reader.alignment == alignment
    assert [t.data_offset - reader.data_offset for t in reader.tensors] == [0, alignment]
    for tensor, values in zip(reader.tensors, data):
        np.testing.assert_array_equal(tensor.data, values)


@pytest.mark.parametrize("endianess", [GGUFEndian.LITTLE, GGUFEndian.BIG])
def test_new_metadata_empty_arrays(tmp_path, monkeypatch, endianess):
    source = tmp_path / "input.gguf"
    target = tmp_path / "output.gguf"
    writer = GGUFWriter(source, "llama", endianess=endianess)
    types = {"empty.strings": GGUFValueType.STRING, "empty.ints": GGUFValueType.INT16}
    for key, subtype in types.items():
        writer.add_key_value(key, [], GGUFValueType.ARRAY, subtype)
    writer.add_tensor("weight", np.array([1, 2, 3], dtype=np.int8))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    monkeypatch.setattr(sys, "argv", ["gguf-new-metadata", str(source), str(target), "--force"])
    gguf_new_metadata.main()

    reader = GGUFReader(target)
    assert reader.endianess == endianess
    for key, subtype in types.items():
        assert reader.fields[key].types == [GGUFValueType.ARRAY, subtype]
        assert reader.fields[key].contents() == []
    assert reader.tensors[0].data.tolist() == [1, 2, 3]


@pytest.mark.parametrize("small_first_shard", [False, True])
def test_spooled_tensor_shards(tmp_path, small_first_shard):
    path = tmp_path / "model.gguf"
    writer = GGUFWriter(path, "llama", use_temp_file=True, split_max_tensors=2, small_first_shard=small_first_shard)
    data = [np.arange(n, dtype=np.int8) for n in [3, 65, 17, 0, 9]]
    for i, values in enumerate(data):
        writer.add_tensor(f"tensor{i}", values)
    writer.add_custom_alignment(64)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    shards = [GGUFReader(shard) for shard in writer.format_shard_names(path)]
    assert [len(shard.tensors) for shard in shards] == ([0] if small_first_shard else []) + [2, 2, 1]
    tensors = [tensor for shard in shards for tensor in shard.tensors]
    for i, tensor in enumerate(tensors):
        assert tensor.name == f"tensor{i}"
        np.testing.assert_array_equal(tensor.data, data[i])
