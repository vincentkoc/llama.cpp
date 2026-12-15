#include "ggml-backend.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <sys/resource.h>
#include <unistd.h>

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.offload_kqv = false;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);

    std::string path = (std::filesystem::temp_directory_path() / "llama-state-XXXXXX").string();
    int fd = mkstemp(path.data());
    GGML_ASSERT(fd >= 0 && close(fd) == 0);
    gguf_context * writer = gguf_init_empty();
    GGML_ASSERT(gguf_write_to_file(writer, path.c_str(), false));
    GGML_ASSERT(std::filesystem::file_size(path) == gguf_get_meta_size(writer));

    GGML_ASSERT(llama_state_save_file(ctx.get(), path.c_str(), nullptr, 0));
    GGML_ASSERT(llama_state_seq_save_file(ctx.get(), path.c_str(), 0, nullptr, 0) > 0);

    struct rlimit original;
    GGML_ASSERT(getrlimit(RLIMIT_FSIZE, &original) == 0);
    struct rlimit limited = original;
    limited.rlim_cur = 0;
    auto handler = std::signal(SIGXFSZ, SIG_IGN);
    GGML_ASSERT(handler != SIG_ERR && setrlimit(RLIMIT_FSIZE, &limited) == 0);

    const bool written = gguf_write_to_file(writer, path.c_str(), false);
    const auto gguf_size = std::filesystem::file_size(path);
    gguf_free(writer);
    const bool full = llama_state_save_file(ctx.get(), path.c_str(), nullptr, 0);
    const size_t seq = llama_state_seq_save_file(ctx.get(), path.c_str(), 0, nullptr, 0);

    GGML_ASSERT(setrlimit(RLIMIT_FSIZE, &original) == 0 && std::signal(SIGXFSZ, handler) != SIG_ERR);
    const auto size = std::filesystem::file_size(path);
    GGML_ASSERT(std::remove(path.c_str()) == 0);
    std::fprintf(stderr, "full %d, sequence %zu, file size %llu\n", int(full), seq, (unsigned long long) size);
    GGML_ASSERT(!written && gguf_size == 0);
    GGML_ASSERT(!full && seq == 0 && size == 0);
    ctx.reset();
    model.reset();
    llama_backend_free();
}
