#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"
#include "nmse.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

static bool get_logits(llama_model * model, llama_context * lctx,
        const std::vector<llama_token> & tokens, std::vector<float> & logits) {
    const uint32_t n_batch = llama_n_batch(lctx);
    const size_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (n_batch == 0) {
        LOG_ERR("%s: batch size must be positive\n", __func__);
        return false;
    }
    if (tokens.empty() || tokens.size() > llama_n_ctx_seq(lctx) || tokens.size() > std::numeric_limits<int32_t>::max()) {
        LOG_ERR("%s: prompt length %zu does not fit the context\n", __func__, tokens.size());
        return false;
    }
    if ((!llama_get_causal_attn(lctx) || !llama_get_memory(lctx)) && tokens.size() > llama_n_ubatch(lctx)) {
        LOG_ERR("%s: this model requires the entire prompt in one batch; increase -b and -ub to at least %zu\n", __func__, tokens.size());
        return false;
    }
    const int32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    for (int32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (n_vocab == 0 || tokens.size() > logits.max_size()/n_vocab) {
        LOG_ERR("%s: results exceed the maximum logit vector size\n", __func__);
        return false;
    }
    logits.reserve(tokens.size()*n_vocab);
    for (int32_t pos = 0; pos < n_tokens;) {
        const int32_t count = std::min<uint32_t>(n_batch, n_tokens - pos);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(pos, count))) {
            LOG_ERR("%s: failed to decode batch at position %d\n", __func__, pos);
            return false;
        }
        for (int32_t i = 0; i < count; ++i) {
            const float * row = llama_get_logits_ith(lctx, i);
            if (!row) {
                LOG_ERR("%s: missing logits at position %d\n", __func__, pos + i);
                return false;
            }
            logits.insert(logits.end(), row, row + n_vocab);
        }
        pos += count;
    }
    return true;
}

int main(int argc, char ** argv) {
    common_params params;
    params.escape = false;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_RESULTS)) {
        return 1;
    }
    if (params.out_file.empty()) {
        LOG_ERR("%s: an output file must be specified", __func__);
        return 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);
    common_init_result_ptr llama_init = common_init_from_params(params);
    struct llama_model   * model = llama_init->model();
    struct llama_context * lctx  = llama_init->context();
    if (model == nullptr) {
        LOG_ERR("%s: unable to load model\n", __func__);
        return 1;
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    const std::vector<llama_token> tokens_calc = common_tokenize(lctx, params.prompt, true);
    std::vector<float> logits_calc;
    if (!get_logits(model, lctx, tokens_calc, logits_calc)) {
        common_log_drain(common_log_main());
        return 1;
    }
    GGML_ASSERT(logits_calc.size() == tokens_calc.size()*n_vocab);

    struct gguf_init_params gguf_params = {
        /*.no_alloc   =*/ true,
        /*.ctx        =*/ nullptr,
    };
    gguf_context_ptr gguf_ctx_model(gguf_init_from_file(params.model.path.c_str(), gguf_params));

    if (params.check) {
        LOG_INF("%s: loading results from %s...\n", __func__, params.out_file.c_str());
        gguf_context_ptr gguf_ctx;
        {
            struct gguf_init_params gguf_params = {
                /*no_alloc =*/ true,
                /*ctx      =*/ nullptr,
            };
            gguf_ctx.reset(gguf_init_from_file(params.out_file.c_str(), gguf_params));
        }
        const std::string path_model_disk = gguf_get_val_str(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), "path_model"));
        GGML_ASSERT(path_model_disk == params.model.path); // TODO better checks

        auto load_tensor_data = [&](const std::string & name, void * dst, const size_t size){
            const int64_t tid    = gguf_find_tensor(gguf_ctx.get(), name.c_str());
            const size_t  offset = gguf_get_data_offset(gguf_ctx.get()) + gguf_get_tensor_offset(gguf_ctx.get(), tid);
            GGML_ASSERT(size == gguf_get_tensor_size(gguf_ctx.get(), tid));

            FILE * file = ggml_fopen(params.out_file.c_str(), "rb");
            if (file == nullptr) {
                throw std::runtime_error("failed to open results file");
            }
            if (fseek(file, offset, SEEK_SET) != 0) {
                throw std::runtime_error("fseek failed");
            }
            const size_t nbytes_read = fread(dst, 1, size, file);
            if (nbytes_read != size) {
                throw std::runtime_error("fread failed");
            }
        };

        std::vector<llama_token> tokens_disk(tokens_calc.size());
        load_tensor_data("tokens", tokens_disk.data(), tokens_disk.size()*sizeof(llama_token));
        GGML_ASSERT(tokens_disk.size() == tokens_calc.size());
        for (size_t i = 0; i < tokens_calc.size(); i++) {
            GGML_ASSERT(tokens_disk[i] == tokens_calc[i]);
        }

        std::vector<float> logits_disk(logits_calc.size());
        load_tensor_data("logits", logits_disk.data(), logits_disk.size()*sizeof(float));
        const double nmse_val = nmse(logits_disk, logits_calc);
        LOG_INF("%s: NMSE=%.3e\n", __func__, nmse_val);

        if (!(nmse_val <= 1e-6)) {
            printf("\033[1;31mFAIL\033[0m\n");
            return 1;
        }

        printf("\033[1;32mOK\033[0m\n");
        return 0;
    }

    ggml_context_ptr ggml_ctx_calc;
    {
        const size_t size_tokens = tokens_calc.size()*sizeof(llama_token) + ggml_tensor_overhead();
        const size_t size_logits = logits_calc.size()*sizeof(float)  + ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ size_tokens + size_logits,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ false,
        };
        ggml_ctx_calc.reset(ggml_init(params));
    }

    gguf_context_ptr gguf_ctx(gguf_init_empty());
    gguf_set_val_str(gguf_ctx.get(), "path_model", params.model.path.c_str());
    {
        ggml_tensor * t_tokens = ggml_new_tensor_1d(ggml_ctx_calc.get(), GGML_TYPE_I32, tokens_calc.size());
        ggml_set_name(t_tokens, "tokens");
        int32_t * tokens_data = (int32_t *) t_tokens->data;
        for (uint32_t i = 0; i < tokens_calc.size(); i++) {
            tokens_data[i] = tokens_calc[i];
        }
        gguf_add_tensor(gguf_ctx.get(), t_tokens);
    }
    {
        ggml_tensor * t_logits = ggml_new_tensor_2d(ggml_ctx_calc.get(), GGML_TYPE_F32, n_vocab, tokens_calc.size());
        ggml_set_name(t_logits, "logits");
        std::copy(logits_calc.begin(), logits_calc.end(), ggml_get_data_f32(t_logits));
        gguf_add_tensor(gguf_ctx.get(), t_logits);
    }
    LOG_INF("%s: writing results to %s...\n", __func__, params.out_file.c_str());
    return gguf_write_to_file(gguf_ctx.get(), params.out_file.c_str(), /*only_meta =*/ false) ? 0 : 1;
}

