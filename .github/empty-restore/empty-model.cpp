#include "llama.h"

#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    int failures = 0;
    for (bool unified : { false, true }) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_seq_max = 3;
        cp.n_batch = 32;
        cp.n_ubatch = 32;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.kv_unified = unified;
        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) return 4;
        auto batch = llama_batch_init(6, 0, 1);
        batch.n_tokens = 6;
        for (int i = 0; i < 6; ++i) {
            batch.token[i] = 10 + i % 3;
            batch.pos[i] = i % 3;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = i / 3;
            batch.logits[i] = i == 5;
        }
        if (llama_decode(ctx, batch)) return 5;
        llama_batch_free(batch);
        auto memory = llama_get_memory(ctx);
        const auto before = llama_memory_seq_pos_max(memory, 1);
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 2));
        const auto written = llama_state_seq_get_data(ctx, state.data(), state.size(), 2);
        const auto restored = llama_state_seq_set_data(ctx, state.data(), state.size(), 1);
        const auto after = llama_memory_seq_pos_max(memory, 1);
        const auto sibling = llama_memory_seq_pos_max(memory, 0);
        const bool ok = before == 2 && after == -1 && sibling == 2 &&
                        written == state.size() && restored == state.size();
        failures += !ok;
        std::printf("TRAINED_EMPTY unified=%d before=%d after=%d sibling=%d ok=%d\n",
                unified, before, after, sibling, ok);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    std::printf("TRAINED_EMPTY cases=2 failures=%d\n", failures);
    return failures ? 17 : 0;
}
