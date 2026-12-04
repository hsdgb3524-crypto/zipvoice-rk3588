#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ORT_LIBRARY:?Set ORT_LIBRARY to the absolute target libonnxruntime.so path}"
build_dir="${ZV_BUILD_DIR:-$root/build}"
cmake -S "$root" -B "$build_dir" -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" -DORT_LIBRARY="$ORT_LIBRARY" -DZV_BUILD_TESTS="${ZV_BUILD_TESTS:-ON}" -DZV_INSTALL_RPATH="${ZV_INSTALL_RPATH:-\$ORIGIN}"
cmake --build "$build_dir" --parallel "${BUILD_JOBS:-2}"
if [[ "${ZV_BUILD_TESTS:-ON}" == ON ]]; then
  ctest --test-dir "$build_dir" --output-on-failure
fi
