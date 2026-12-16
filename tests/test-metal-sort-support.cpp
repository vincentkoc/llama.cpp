#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <cstdio>
#include <initializer_list>

static bool check(ggml_backend_dev_t dev, ggml_context * ctx, ggml_tensor * input, bool expected) {
    for (auto * op : {ggml_argsort(ctx, input, GGML_SORT_ORDER_ASC), ggml_top_k(ctx, input, 1)}) {
        if (ggml_backend_dev_supports_op(dev, op) != expected) {
            fprintf(stderr, "%s: unexpected %s support for %s with width %lld and column stride %zu\n",
                    ggml_backend_dev_name(dev), ggml_op_name(op->op), ggml_type_name(input->type),
                    (long long) input->ne[0], input->nb[0]);
            return false;
        }
    }
    return true;
}

int main() {
    ggml_backend_load_all();
    auto * reg = ggml_backend_reg_by_name("MTL");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        fprintf(stderr, "No Metal device available\n");
        return 77;
    }

    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        auto * dev = ggml_backend_reg_dev_get(reg, i);
        ggml_context_ptr ctx(ggml_init({32*ggml_tensor_overhead(), nullptr, true}));
        GGML_ASSERT(ctx);
        auto * f32 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
        auto * padded = ggml_view_2d(ctx.get(), f32, 4, 3, f32->nb[1], 0);
        auto * single = ggml_transpose(ctx.get(), ggml_view_2d(ctx.get(), f32, 4, 1, f32->nb[1], 0));
        auto * f16 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 8, 3);
        if (!check(dev, ctx.get(), f32, true) || !check(dev, ctx.get(), padded, true) ||
            !check(dev, ctx.get(), single, true) || !check(dev, ctx.get(), ggml_transpose(ctx.get(), f32), false) ||
            !check(dev, ctx.get(), f16, false)) {
            return 1;
        }
    }
    return 0;
}
