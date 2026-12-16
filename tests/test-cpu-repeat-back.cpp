#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <cstdio>

static bool check(ggml_backend_dev_t dev, ggml_context * ctx, ggml_tensor * src, ggml_tensor * shape, bool expected) {
    ggml_tensor * op = ggml_repeat_back(ctx, src, shape);
    const bool supported = ggml_backend_dev_supports_op(dev, op);
    if (supported != expected) {
        fprintf(stderr, "REPEAT_BACK support for %s with column stride %zu: expected %d, got %d\n",
                ggml_type_name(src->type), src->nb[0], expected, supported);
    }
    return supported == expected;
}

int main() {
    ggml_backend_load_all();
    auto * reg = ggml_backend_reg_by_name("CPU");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        return 77;
    }

    bool ok = true;
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        auto * dev = ggml_backend_reg_dev_get(reg, i);
        ggml_context_ptr ctx(ggml_init({32*ggml_tensor_overhead(), nullptr, true}));
        GGML_ASSERT(ctx);
        auto * shape = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2, 2);
        auto * f32 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
        auto * padded = ggml_view_2d(ctx.get(), f32, 4, 4, f32->nb[1], 0);
        auto * transposed = ggml_transpose(ctx.get(), f32);
        auto * f16 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 4, 4);
        auto * empty = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 0, 4);
        const struct {
            ggml_tensor * src;
            ggml_tensor * dst_shape;
            bool expected;
        } cases[] = {{f32, shape, true}, {padded, shape, true}, {f16, shape, false},
                     {transposed, shape, false}, {empty, empty, true}};
        for (const auto & c : cases) {
            if (!check(dev, ctx.get(), c.src, c.dst_shape, c.expected)) {
                ok = false;
            }
        }
    }
    return ok ? 0 : 1;
}
