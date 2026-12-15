#pragma once

#include "ggml.h"

#include <limits>
#include <vector>

// normalized mean squared error = mse(a, b) / mse(a, 0)
inline double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        const double a_i = a[i];
        const double b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    if (mse_a_0 == 0.0) {
        return mse_a_b == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return mse_a_b / mse_a_0;
}
