#!/bin/bash
# build.sh <out dir> — the Engram host tools (no CUDA, no GPU): hashcheck, cachesim, libpackcheck on any host (the Mac
# too); iobench, iocheck, storecheck on Linux (a node, inside the project's dev container). Sources: engine/src/kernels/engram.
set -euo pipefail
E=$(cd "$(dirname "$0")/../.." && pwd)  # engine/
O=${1:?out dir}
mkdir -p "$O"
CXX=${CXX:-c++}
F=(-std=c++17 -O2 -Wall -Wextra -DPLUS_NS=dsv41 -I "$E/src" -I "$E/tests/engram")
H=(-x c++ "$E/src/kernels/engram/hash.cu" -x none)
$CXX "${F[@]}" "${H[@]}" "$E/tests/engram/hashcheck.cc" -o "$O/hashcheck"
$CXX "${F[@]}" "$E/tests/engram/cachesim.cc" -o "$O/cachesim" -lpthread
case $(uname) in Darwin) so=dylib ;; *) so=so ;; esac
$CXX "${F[@]}" -shared -fPIC "$E/tests/engram/packcheck.cc" -o "$O/libpackcheck.$so"
if [ "$(uname)" = Linux ]; then
  S=(-x c++ "$E/src/kernels/engram/store.cu" -x none)
  $CXX "${F[@]}" "$E/tests/engram/iobench.cc" -o "$O/iobench"
  $CXX "${F[@]}" "$E/tests/engram/iocheck.cc" -o "$O/iocheck"
  $CXX "${F[@]}" "${H[@]}" "${S[@]}" "$E/tests/engram/storecheck.cc" -o "$O/storecheck" -lpthread
fi
echo "engram tools → $O"
