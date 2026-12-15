#include <cstdlib>

int llama_completion(int argc, char ** argv);

int main(int argc, char ** argv) {
    // Observe the entry point's output before C runtime teardown flushes stdio.
    std::_Exit(llama_completion(argc, argv));
}
