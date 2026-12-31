#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for program in gram_layout products training streams sequence vision; do
    "build/$program"
done
