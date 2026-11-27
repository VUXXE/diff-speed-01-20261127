#!/usr/bin/env bash
set -euo pipefail
FLAGS="--target=wasm32 -Os -fno-vectorize -fno-slp-vectorize -msimd128 -mbulk-memory -mnontrapping-fptoint -fno-delete-null-pointer-checks -nostdlib -Wl,--no-entry -Wl,--import-memory -Wl,--allow-undefined -Wl,--stack-first -Wl,-z,stack-size=16384 -Wl,--strip-all"
clang $FLAGS -DJSON_ONLY src/diff.c -o d.wasm
clang $FLAGS -DRAW_ONLY  src/diff.c -o s.wasm
ls -lh d.wasm s.wasm
