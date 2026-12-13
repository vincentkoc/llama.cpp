from pathlib import Path
import hashlib
import os
import re
import subprocess
import urllib.request

BASE = '399702005da545c6b8bb2b1bac7c980c078b0f87'
source = Path('src/llama-context.cpp')
fixed = source.read_bytes()
build = Path('.build/pending-restore')
model = Path('.build/stories15M-q4_0.gguf')
model.parent.mkdir(exist_ok=True)
with urllib.request.urlopen('https://huggingface.co/ggml-org-dev/stories15M/resolve/main/stories15M-q4_0.gguf', timeout=60) as response:
    data = response.read(32 * 1024 * 1024 + 1)
assert len(data) <= 32 * 1024 * 1024
assert hashlib.sha256(data).hexdigest() == '66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739'
model.write_bytes(data)

def compile_test():
    subprocess.run(['cmake', '--build', str(build), '--config', 'Debug', '--parallel', '3', '--target', 'test-llama-context', 'test-llama-archs'], check=True)

def run_cases(filter, expected_failures, expected_count):
    name = 'test-llama-context' + ('.exe' if os.name == 'nt' else '')
    binaries = [p for p in build.rglob(name) if p.is_file()]
    assert len(binaries) == 1, binaries
    result = subprocess.run([
        str(binaries[0].resolve()), '--test', filter, '-m', str(model.resolve()),
        '-c', '256', '-b', '32', '-ub', '32', '-t', '1', '-n', '1', '--seed', '172', '-ngl', '0', '-fa', 'off',
    ], cwd=build, capture_output=True, text=True)
    output = re.sub(r'\x1b\[[0-9;]*m', '', result.stdout + result.stderr)
    summary = {}
    for line in output.splitlines():
        if line.startswith('pending_restore_'):
            print(line)
        match = re.match(r'^(cases|passed|skipped|failed)\s*:\s*(\d+)', line)
        if match:
            summary[match[1]] = int(match[2])
    print('SUMMARY', filter, summary, flush=True)
    if summary.get('cases') != expected_count or summary.get('failed') != expected_failures:
        print(output[-12000:])
    assert summary.get('cases') == expected_count and summary.get('failed') == expected_failures
    assert result.returncode == (1 if expected_failures else 0), result.returncode

try:
    source.write_bytes(subprocess.check_output(['git', 'show', BASE + ':' + source.as_posix()]))
    subprocess.run([
        'cmake', '-S', '.', '-B', str(build), '-DCMAKE_BUILD_TYPE=Debug',
        '-DBUILD_SHARED_LIBS=OFF', '-DGGML_BACKEND_DL=OFF', '-DGGML_NATIVE=OFF',
        '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF', '-DGGML_OPENMP=OFF',
        '-DLLAMA_BUILD_COMMON=ON', '-DLLAMA_BUILD_TESTS=ON',
        '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_CURL=OFF',
    ], check=True)
    compile_test()
    run_cases('pending_restore_.*', 4, 8)
finally:
    source.write_bytes(fixed)

compile_test()
run_cases('pending_restore_.*', 0, 8)
run_cases('baseline|seq_rm|state_load|cp_h|cp_d|cp_h_s|cp_d_s|rt|ps|rf|rot|frag', 0, 12)

models = build / 'generated'
models.mkdir(exist_ok=True)
arch_name = 'test-llama-archs' + ('.exe' if os.name == 'nt' else '')
context_name = 'test-llama-context' + ('.exe' if os.name == 'nt' else '')
arch_binary = next(p for p in build.rglob(arch_name) if p.is_file())
context_binary = next(p for p in build.rglob(context_name) if p.is_file())
result = subprocess.run([str(arch_binary.resolve()), '-o', str(models.resolve())], capture_output=True, text=True)
assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-6000:]
count = len(list(models.glob('*.gguf')))
assert count >= 100, count
result = subprocess.run([
    str(context_binary.resolve()), '--models', str(models.resolve()), '--test', 'pending_restore_.*',
    '--parallel', '2', '-c', '256', '-b', '32', '-ub', '32', '-t', '1', '-n', '1', '--seed', '172', '-ngl', '0', '-fa', 'off',
], cwd=build, capture_output=True, text=True)
print('Generated model count:', count)
print(result.stdout[-12000:])
if result.returncode:
    print(result.stderr[-30000:])
assert result.returncode == 0, 'Generated-model restore checks failed'
