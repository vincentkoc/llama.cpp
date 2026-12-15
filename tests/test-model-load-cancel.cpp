#include "llama.h"
#include "common.h"

#include <cstdlib>

int main(int argc, char *argv[] ) {
    auto * model_path = common_get_model_or_exit(argc, argv);
    auto * file = fopen(model_path, "r");
    if (file == nullptr) {
        fprintf(stderr, "no model at '%s' found\n", model_path);
        return EXIT_FAILURE;
    }

    fprintf(stderr, "using '%s'\n", model_path);
    fclose(file);

    struct load_progress {
        bool continued = false;
        bool cancelled = false;
        bool called_after_cancel = false;
    } state;

    llama_backend_init();
    auto params = llama_model_params{};
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.progress_callback_user_data = &state;
    params.progress_callback = [](float progress, void * ctx) {
        auto & observed = *static_cast<load_progress *>(ctx);
        if (observed.cancelled) {
            observed.called_after_cancel = true;
            return false;
        }
        if (progress < 0.5f) {
            observed.continued = true;
            return true;
        }
        observed.cancelled = true;
        return false;
    };
    auto * model = llama_model_load_from_file(model_path, params);
    const bool ok = model == nullptr && state.continued && state.cancelled && !state.called_after_cancel;
    if (!ok) {
        fprintf(stderr, "expected the progress callback to continue loading and then cancel it\n");
    }
    if (model != nullptr) {
        llama_model_free(model);
    }
    llama_backend_free();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
