#include "../src/llama-mmap.h"
#include "ggml.h"

#include <cstdio>
#include <memory>
#include <stdexcept>

int main() {
    std::unique_ptr<FILE, decltype(&std::fclose)> fp(std::tmpfile(), std::fclose);
    GGML_ASSERT(fp);
    const uint8_t input[] = {11, 22, 33};
    GGML_ASSERT(std::fwrite(input, 1, sizeof(input), fp.get()) == sizeof(input));
    GGML_ASSERT(std::fflush(fp.get()) == 0);

    llama_file file(fp.get());
    uint8_t tail[2] = {};
    file.seek(1, SEEK_SET);
    file.read_raw(tail, sizeof(tail));
    GGML_ASSERT(tail[0] == 22 && tail[1] == 33);
    file.read_raw(tail, 0);
    GGML_ASSERT(file.tell() == sizeof(input));
    for (size_t offset = sizeof(input) - 1; offset <= sizeof(input) + 1; ++offset) {
        file.seek(offset, SEEK_SET);
        bool rejected = false;
        try {
            file.read_raw(tail, sizeof(tail));
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        GGML_ASSERT(rejected);
    }
}
