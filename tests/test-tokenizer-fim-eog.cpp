#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <initializer_list>

static void check_aliases(size_t n_tokens, bool explicit_ids) {
    const char * tokens[] = {
        "<unk>", "<s>", "</s>", "<0x0A>", "[PAD]", "<PAD>", "<reponame>", "<REPO>",
        "<|plamo:file_separator|>", "<|file_sep|>", "a", "b", "c",
    };
    gguf_context_ptr metadata(gguf_init_empty());
    gguf_set_val_str(metadata.get(), "general.architecture", "llama");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.tokens", tokens, n_tokens);
    if (explicit_ids) {
        gguf_set_val_u32(metadata.get(), "tokenizer.ggml.fim_pad_token_id", 5);
        gguf_set_val_u32(metadata.get(), "tokenizer.ggml.fim_rep_token_id", 7);
        gguf_set_val_u32(metadata.get(), "tokenizer.ggml.fim_sep_token_id", 9);
    }

    auto params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), nullptr, nullptr, params));
    GGML_ASSERT(model);
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    GGML_ASSERT(llama_vocab_fim_pad(vocab) == (explicit_ids ? 5 : 4));
    GGML_ASSERT(llama_vocab_fim_rep(vocab) == (explicit_ids ? 7 : 6));
    GGML_ASSERT(llama_vocab_fim_sep(vocab) == (explicit_ids ? 9 : 8));
    for (llama_token id = 4; id <= 9; ++id) {
        const bool selected = id % 2 == (explicit_ids ? 1 : 0);
        GGML_ASSERT(llama_vocab_is_eog(vocab, id) == selected);
        if (!explicit_ids) {
            GGML_ASSERT(((llama_vocab_get_attr(vocab, id) & LLAMA_TOKEN_ATTR_CONTROL) != 0) == selected);
        }
    }
}

int main() {
    llama_backend_init();
    for (size_t n_tokens : {10, 13}) {
        check_aliases(n_tokens, false);
        check_aliases(n_tokens, true);
    }
    llama_backend_free();
    return 0;
}
