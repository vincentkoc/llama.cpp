#include "llama.h"

#include <cstdio>
#include <cstring>

static bool check_tokens(const char * path, int expected) {
    llama_model_kv_override overrides[2] = {};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::snprintf(overrides[0].key, sizeof(overrides[0].key), "general.name");
    std::snprintf(overrides[0].val_str, sizeof(overrides[0].val_str), "Phi-3");
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.kv_overrides = overrides;
    llama_model * model = llama_model_load_from_file(path, params);
    if (!model) {
        return false;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    int checked = 0;
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        const char * text = llama_vocab_get_text(vocab, id);
        const bool eos = std::strcmp(text, "</s>") == 0;
        if (eos || std::strcmp(text, "<unk>") == 0 || std::strcmp(text, "<s>") == 0 || std::strcmp(text, "<|endoftext|>") == 0) {
            const bool strip = (llama_vocab_get_attr(vocab, id) & LLAMA_TOKEN_ATTR_RSTRIP) != 0;
            GGML_ASSERT(strip == eos);
            ++checked;
        }
    }

    llama_model_free(model);
    return checked == expected;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        return 1;
    }

    llama_backend_init();
    const bool ok = check_tokens(argv[1], 3) && check_tokens(argv[2], 4);
    llama_backend_free();
    return ok ? 0 : 1;
}
