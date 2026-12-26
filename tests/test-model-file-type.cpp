#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"

static bool check_vocab_only(bool explicit_type) {
    gguf_context_ptr metadata(gguf_init_empty());
    gguf_set_val_str(metadata.get(), "general.architecture", "llama");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.model", "no_vocab");
    if (explicit_type) {
        gguf_set_val_u32(metadata.get(), "general.file_type", LLAMA_FTYPE_MOSTLY_Q8_0);
    }

    auto params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), nullptr, nullptr, params));
    GGML_ASSERT(model);
    const auto expected = explicit_type ? LLAMA_FTYPE_MOSTLY_Q8_0 : LLAMA_FTYPE_GUESSED;
    return llama_model_ftype(model.get()) == expected;
}

int main() {
    return check_vocab_only(true) && check_vocab_only(false) ? 0 : 1;
}
