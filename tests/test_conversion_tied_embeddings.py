import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from conversion.base import gguf
from conversion.llama import LlamaModel


class TestTiedEmbeddings(unittest.TestCase):
    def make_model(self, path, tensors, tied, **config):
        config.update(model_type="llama", architectures=["LlamaForCausalLM"], tie_word_embeddings=tied,
                      num_hidden_layers=1, hidden_size=4, num_attention_heads=1, num_key_value_heads=1)
        (path / "config.json").write_text(json.dumps(config))
        save_file(tensors, str(path / "model.safetensors"))
        return LlamaModel(path, gguf.LlamaFileType.ALL_F32, path / "model.gguf")

    def test_quantized_head_keeps_its_source_name(self):
        for source in ("config", "sidecar", "scale"):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                tensors = {"lm_head.weight": torch.ones(4, 4)}
                config = {}
                if source == "config":
                    config["quantization_config"] = {"quant_method": "modelopt"}
                elif source == "sidecar":
                    (path / "hf_quant_config.json").write_text(json.dumps({"quantization": {"quant_algo": "MIXED_PRECISION"}}))
                else:
                    tensors["lm_head.weight_scale"] = torch.ones(1)
                model = self.make_model(path, tensors, True, **config)
                self.assertEqual(model.model_tensors.keys(), tensors.keys())

    def test_llama_embedding_tensor_names(self):
        head = "lm_head.weight"
        embed = "model.embed_tokens.weight"
        cases = (
            (True, {head: "token_embd.weight"}),
            (True, {embed: "token_embd.weight"}),
            (True, {head: "output.weight", embed: "token_embd.weight"}),
            (True, {head: "output.weight", "model.tok_embeddings.weight": "token_embd.weight"}),
            (False, {head: "output.weight"}),
        )
        for tied, names in cases:
            with self.subTest(tied=tied, names=names), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                tensors = {name: torch.arange(16, dtype=torch.float32).reshape(4, 4) + i for i, name in enumerate(names)}
                output = path / "model.gguf"
                model = self.make_model(path, tensors, tied)
                model.prepare_tensors()
                writer = model.gguf_writer
                writer.write_header_to_file(output)
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()

                actual = {tensor.name: tensor.data for tensor in gguf.GGUFReader(output).tensors}
                self.assertEqual(set(actual), set(names.values()))
                for name, mapped in names.items():
                    np.testing.assert_array_equal(actual[mapped], tensors[name].numpy())
