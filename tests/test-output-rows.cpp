#include "ggml-backend.h"
#include "llama-cpp.h"

#include <cstring>

static void check_rows(const char * path, bool embeddings) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    GGML_ASSERT(model);

    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 16;
    cp.n_ubatch = embeddings ? 4 : 2;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.embeddings = embeddings;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.offload_kqv = false;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    GGML_ASSERT(batch);
    for (llama_pos pos = 0; pos < 4; ++pos) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, pos + 1);
        GGML_ASSERT(idx == pos && llama_batch_ext_set_pos(batch.get(), idx, &pos));
        GGML_ASSERT(llama_batch_ext_set_output_logits(batch.get(), idx, embeddings || pos % 2 != 0));
    }
    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

    const float * base = embeddings ? llama_get_embeddings(ctx.get()) : llama_get_logits(ctx.get());
    const auto get_row = embeddings ? llama_get_embeddings_ith : llama_get_logits_ith;
    const int width = embeddings ? llama_model_n_embd_out(model.get()) : llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const int count = embeddings ? 4 : 2;
    GGML_ASSERT(base && width > 0);
    for (int row = 0; row < count; ++row) {
        const int idx = embeddings ? row : 2*row + 1;
        GGML_ASSERT(get_row(ctx.get(), idx) == base + row*width);
        GGML_ASSERT(get_row(ctx.get(), row - count) == base + row*width);
    }
    if (!embeddings) {
        GGML_ASSERT(get_row(ctx.get(), 0) == nullptr);
        GGML_ASSERT(get_row(ctx.get(), 2) == nullptr);
    }
    GGML_ASSERT(get_row(ctx.get(), -count - 1) == nullptr);
    GGML_ASSERT(get_row(ctx.get(), 4) == nullptr);
    GGML_ASSERT(get_row(ctx.get(), cp.n_batch) == nullptr);
    GGML_ASSERT(get_row(ctx.get(), -1) == base + (count - 1)*width);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3 && (!std::strcmp(argv[2], "logits") || !std::strcmp(argv[2], "embeddings")));
    llama_backend_init();
    ggml_backend_load_all();
    check_rows(argv[1], !std::strcmp(argv[2], "embeddings"));
    llama_backend_free();
}
