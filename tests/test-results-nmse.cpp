#include "../tools/results/nmse.h"

#include <cmath>

int main() {
    GGML_ASSERT(nmse({0.0f, -0.0f}, {-0.0f, 0.0f}) == 0.0);
    GGML_ASSERT(nmse({0.0f}, {1.0f}) == std::numeric_limits<double>::infinity());
    for (float value : {std::ldexp(1.0f, 100), std::ldexp(1.0f, -100)}) {
        GGML_ASSERT(nmse({value}, {0.0f}) == 1.0);
    }
    return 0;
}
