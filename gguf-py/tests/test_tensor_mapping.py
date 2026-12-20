from gguf import MODEL_ARCH, get_tensor_name_map


def test_architecture_specific_block_aliases():
    post_attention = "model.layers.0.post_attention_layernorm.weight"
    residual = "model.layers.0.residual_layernorm.weight"
    suffixes = (".weight",)

    arctic = get_tensor_name_map(MODEL_ARCH.ARCTIC, 1)
    assert arctic.get_name(post_attention, suffixes) == "blk.0.ffn_norm_exps.weight"
    assert arctic.get_name(residual, suffixes) == "blk.0.ffn_norm.weight"

    llama = get_tensor_name_map(MODEL_ARCH.LLAMA, 1)
    assert llama.get_name(post_attention, suffixes) == "blk.0.ffn_norm.weight"
    assert llama.get_name(residual, suffixes) is None
