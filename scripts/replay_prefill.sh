#!/usr/bin/env bash
# Re-run the same comparison with the prior and current static libraries.
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
old="$(realpath "${1:?pass the R2 libmoksha.a path}")"
out="$(mktemp -d)"
echo "Results directory $out"
make -j4 EXTRA_CXXFLAGS=-Wno-error build/bin/pf_matrix build/bin/test_pf_math build/bin/pf_compare
build/bin/test_pf_math
build/bin/pf_compare
g++ -std=c++20 -O3 -I. tests/pf_matrix.cpp "$old" -pthread -o "$out/base"
cp build/bin/pf_matrix "$out/new"
cd "$out"
export MOKSHA_PF_WIDE=1 MOKSHA_PF_GDN=1 MOKSHA_PF_SHARED=1 MOKSHA_PF_ROUTED=1 MOKSHA_IQ3_X4=1
cases="gdnmoe ptq q40 gdn f16 split moe gdnptq iq3 dense llama"
for i in $cases; do
    ./base create "$i" "$i.gguf"
    ./base verify "$i" "$i.gguf" 2 256 "$i.bin"
    MOKSHA_TRACE=1 ./new verify "$i" "$i.gguf" 2 256 temp.bin 2>"$i.trace"
    cmp "$i.bin" temp.bin
done
echo 'case,pair,previous_ms,current_ms' >bench.csv
for pair in $(seq 1 30); do
    for i in $cases; do
        a=$(./base benchmark "$i" "$i.gguf" 2 256 temp.bin)
        cmp "$i.bin" temp.bin
        b=$(./new benchmark "$i" "$i.gguf" 2 256 temp.bin)
        cmp "$i.bin" temp.bin
        echo "$i,$pair,$a,$b" >>bench.csv
    done
done
node "$root/tests/cross_stats.mjs" bench.csv >summary.json
