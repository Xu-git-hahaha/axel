#!/usr/bin/env bash
# Use a C++17 compiler and the system Level Zero loader.
set -eu
: "${CXX:=g++}"
mkdir -p build
common=(-std=c++17 -Iinclude -pthread)
compile() {
    local source="$1" object="$2"
    shift 2
    "$CXX" "${common[@]}" "$@" -MMD -MF "$object.d" -c "$source" -o "$object"
}
compile_generator() {
    compile "native/$1.cpp" "build/$1.o" -Inative/deps/ngen -O0 -fno-operator-names
}
