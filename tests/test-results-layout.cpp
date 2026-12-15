#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3);
    gguf_context_ptr model(gguf_init_from_file(argv[1], {true, nullptr}));
    GGML_ASSERT(model);
    const int64_t key = gguf_find_key(model.get(), "tokenizer.ggml.tokens");
    GGML_ASSERT(key >= 0);
    const int64_t n_vocab = gguf_get_arr_n(model.get(), key);

    ggml_context * raw = nullptr;
    gguf_context_ptr result(gguf_init_from_file(argv[2], {true, &raw}));
    ggml_context_ptr tensors(raw);
    GGML_ASSERT(result && tensors);
    const ggml_tensor * tokens = ggml_get_tensor(tensors.get(), "tokens");
    const ggml_tensor * logits = ggml_get_tensor(tensors.get(), "logits");
    GGML_ASSERT(tokens && logits && tokens->type == GGML_TYPE_I32 && logits->type == GGML_TYPE_F32);
    GGML_ASSERT(logits->ne[0] == n_vocab && logits->ne[1] == ggml_nelements(tokens));
    GGML_ASSERT(logits->ne[2] == 1 && logits->ne[3] == 1);
    return 0;
}
