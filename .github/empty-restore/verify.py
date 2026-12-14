from pathlib import Path
import os
import re
import subprocess
import hashlib
import urllib.request

BASE = '399702005da545c6b8bb2b1bac7c980c078b0f87'
PREVIOUS = '59f1518d51d8d2521ee7b18f345a1f650846e25e'
source = Path('src/llama-kv-cache.cpp')
fixed = source.read_bytes()
build = Path('.build/empty-restore')

def compile_test():
    subprocess.run(['cmake', '--build', str(build), '--config', 'Debug', '--parallel', '3', '--target', 'test-kv-cache', 'empty-restore-model'], check=True)

def executable(name):
    filename = name + ('.exe' if os.name == 'nt' else '')
    matches = [p for p in build.rglob(filename) if p.is_file()]
    assert len(matches) == 1, matches
    return str(matches[0].resolve())

def run_matrix(expected):
    result = subprocess.run([executable('test-kv-cache')], capture_output=True, text=True)
    matches = re.findall(r'RESTORE_MATRIX cases=(\d+) failures=(\d+)', result.stdout)
    if len(matches) != 1:
        print(result.stdout[-12000:])
        print(result.stderr[-12000:])
    assert matches == [('255', str(expected))], matches
    assert result.returncode == (17 if expected else 0), result.returncode
    print(f'RESTORE_MATRIX cases=255 failures={expected}', flush=True)

def run_model(expected):
    result = subprocess.run([executable('empty-restore-model'), str(model.resolve())], capture_output=True, text=True)
    print('\n'.join(line for line in result.stdout.splitlines() if line.startswith('TRAINED_EMPTY')), flush=True)
    assert f'TRAINED_EMPTY cases=2 failures={expected}' in result.stdout, result.stderr[-6000:]
    assert result.returncode == (17 if expected else 0), result.returncode

model = Path('.build/stories15M-q4_0.gguf')
model.parent.mkdir(exist_ok=True)
with urllib.request.urlopen('https://huggingface.co/ggml-org-dev/stories15M/resolve/main/stories15M-q4_0.gguf', timeout=60) as response:
    data = response.read(32 * 1024 * 1024 + 1)
assert len(data) <= 32 * 1024 * 1024
assert hashlib.sha256(data).hexdigest() == '66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739'
model.write_bytes(data)

try:
    source.write_bytes(subprocess.check_output(['git', 'show', BASE + ':' + source.as_posix()]))
    subprocess.run([
        'cmake', '-S', '.github/empty-restore', '-B', str(build), '-DCMAKE_BUILD_TYPE=Debug',
        '-DBUILD_SHARED_LIBS=OFF', '-DGGML_BACKEND_DL=OFF', '-DGGML_NATIVE=OFF',
        '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF', '-DGGML_OPENMP=OFF',
        '-DLLAMA_BUILD_COMMON=ON', '-DLLAMA_BUILD_TESTS=ON',
        '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_CURL=OFF',
    ], check=True)
    compile_test()
    run_matrix(99)
    run_model(2)
    source.write_bytes(subprocess.check_output(['git', 'show', PREVIOUS + ':' + source.as_posix()]))
    compile_test()
    run_matrix(12)
finally:
    source.write_bytes(fixed)

compile_test()
run_matrix(0)
run_model(0)
