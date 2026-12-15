#!/usr/bin/env bash

set -e

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    printf 'Usage: %s <git-repo> <target-folder> [<test-exe>]\n' "$0" >&2
    exit 1
fi

repo=$1
folder=$2
toktest=${3-./test-tokenizer-0}
if [ ! -x "$toktest" ]; then
    printf 'Test executable "%s" not found!\n' "$toktest" >&2
    exit 1
fi

if [ -e "$folder/.git" ]; then
    git -C "$folder" pull
else
    git clone -- "$repo" "$folder"
fi

stage=
if [ "$(uname -m)" = s390x ]; then
    stage=$(mktemp -d)
    trap 'rm -rf -- "$stage"' EXIT
fi
ran=false
status=0
shopt -s nullglob

check_models() {
    local path model
    for path in "$1"/*; do
        if [[ -d "$path" && ! -L "$path" ]]; then
            check_models "$path"
        elif [[ -f "$path" && "$path" == *.gguf ]]; then
            if [[ ! -f "$path.inp" || ! -f "$path.out" ]]; then
                printf 'Found "%s" without matching inp/out files, ignoring...\n' "$path"
                continue
            fi
            model=$path
            if [ -n "$stage" ]; then
                cp "$path" "$path.inp" "$path.out" "$stage/"
                model="$stage/${path##*/}"
                chmod u+w "$model"
                python3 "$(dirname "$0")/../gguf-py/gguf/scripts/gguf_convert_endian.py" "$model" big <<< YES
            fi
            "$toktest" "$model" || status=$?
            if [ -n "$stage" ]; then
                rm -- "$model" "$model.inp" "$model.out"
            fi
            ran=true
        fi
    done
}

check_models "$folder"
if [ "$ran" = false ]; then
    printf 'No tokenizer fixtures with matching inp/out files in "%s"\n' "$folder" >&2
    exit 1
fi
exit "$status"
