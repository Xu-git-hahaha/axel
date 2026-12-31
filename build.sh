#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
: "${OCLOC:=ocloc}"
mkdir -p build
# The generators run on the host. The generated Xe2 instructions run on the GPU.
pids=()
for name in forge tn rank fork_nt fork_tn gate triangle ordered; do
    compile_generator "$name" &
    pids+=("$!")
done
for name in runtime xmx train tape vocab hc sequence delta attention vision; do
    compile "src/$name.cpp" "build/$name.o" -O3 -Wall -Wextra
done
for p in "${pids[@]}"; do wait "$p"; done
(
    cd build
    "$OCLOC" compile -device 0xe223 -file ../native/core.cl -64 \
        -options '-cl-std=CL2.0 -cl-intel-enable-auto-large-GRF-mode -cl-fp32-correctly-rounded-divide-sqrt' \
        -output_no_suffix -output core -q
    "$OCLOC" compile -device 0xe223 -file ../native/vocab.cl -64 \
        -options '-cl-std=CL2.0 -cl-intel-256-GRF-per-thread' \
        -output_no_suffix -output vocab -q
    "$OCLOC" compile -device 0xe223 -file ../native/attention.cl -64 \
        -options '-cl-std=CL2.0 -cl-intel-256-GRF-per-thread -cl-fp32-correctly-rounded-divide-sqrt' \
        -output_no_suffix -output attention -q
    "$OCLOC" compile -device 0xe223 -file ../native/vision.cl -64 \
        -options '-cl-std=CL2.0 -cl-intel-enable-auto-large-GRF-mode -cl-fp32-correctly-rounded-divide-sqrt' \
        -output_no_suffix -output vision -q
    cat ../native/delta.cl ../native/delta_grad.cl > delta.cl
    "$OCLOC" compile -device 0xe223 -file delta.cl -64 \
        -options '-cl-std=CL2.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread' \
        -output_no_suffix -output delta -q
)
objects=(build/{runtime,xmx,train,tape,vocab,hc,sequence,delta,attention,vision,ordered,triangle,forge,tn,rank,fork_nt,fork_tn,gate}.o)
if [[ -z "${AR:-}" ]]; then
    if command -v ar >/dev/null 2>&1; then AR=ar
    elif command -v x86_64-linux-gnu-ar >/dev/null 2>&1; then AR=x86_64-linux-gnu-ar
    elif command -v gcc-ar >/dev/null 2>&1; then AR=gcc-ar
    else AR="$("$CXX" -print-prog-name=ar)"; fi
fi
"$AR" rcs build/libaxel.a "${objects[@]}"
"$CXX" "${common[@]}" -O2 -Wall -Wextra tests/gram_layout.cpp -o build/gram_layout
for program in tests/products tests/optimizer tests/training tests/streams tests/sequence tests/vision tests/generality tests/infra examples/train examples/pretrain examples/resnet50; do
    "$CXX" "${common[@]}" -O3 -Wall -Wextra "$program.cpp" build/libaxel.a -lze_loader -o "build/${program##*/}"
done
