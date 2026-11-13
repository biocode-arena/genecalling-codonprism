#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/bin"

g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra \
    "$DIR/src/codonprism.cpp" -o "$DIR/bin/codonprism"
