#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-build-board}
ort=${ORT_LIBRARY:?Set ORT_LIBRARY to an absolute libonnxruntime.so path}
mkdir -p "$out"
crypto_flags=()
crypto_libs=()
if pkg-config --exists libcrypto; then
 read -r -a crypto_flags <<< "$(pkg-config --cflags libcrypto) -DZV_USE_OPENSSL=1"
 read -r -a crypto_libs <<< "$(pkg-config --libs libcrypto)"
fi
gcc -O2 -fPIC -DUTF8PROC_STATIC -Ithird_party/utf8proc -c third_party/utf8proc/utf8proc.c -o "$out/utf8proc.o"
g++ -O2 -fPIC -std=c++17 -Wall -Wextra -pthread -DUTF8PROC_STATIC \
 -Iinclude -Isrc -Ithird_party/utf8proc -Ithird_party/onnxruntime/include \
 -Ithird_party/nlohmann/include -Ithird_party/picosha2 \
 "${crypto_flags[@]}" -shared src/core.cpp src/frontend.cpp src/dsp.cpp src/reference_audio.cpp src/reference_preparation.cpp src/boundary_cleanup.cpp src/capacity_planner.cpp src/engine.cpp src/rknn_backend.cpp src/c_api.cpp \
 "$out/utf8proc.o" "$ort" -ldl "${crypto_libs[@]}" -Wl,-rpath,"\$ORIGIN:$(dirname "$ort")" -o "$out/libzipvoice_rknn.so"
g++ -O2 -std=c++17 -Wall -Wextra -Iinclude -Ithird_party/nlohmann/include \
 examples/tts_cli.cpp -L"$out" -lzipvoice_rknn -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' -o "$out/zipvoice_tts"
g++ -O2 -std=c++17 -Wall -Wextra -Iinclude -Ithird_party/nlohmann/include \
 examples/agent_cli.cpp -L"$out" -lzipvoice_rknn -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' -o "$out/zipvoice_agent"
g++ -O2 -std=c++17 -Wall -Wextra -pthread src/core.cpp tests/core_test.cpp -o "$out/core_test"
g++ -O2 -std=c++17 -Wall -Wextra -DUTF8PROC_STATIC -Ithird_party/utf8proc \
 src/frontend.cpp src/dsp.cpp tests/dsp_frontend_test.cpp "$out/utf8proc.o" -o "$out/dsp_frontend_test"
"$out/core_test"
g++ -O2 -std=c++17 -Wall -Wextra tests/pool_switch_test.cpp -o "$out/pool_switch_test"
"$out/pool_switch_test"
g++ -O2 -std=c++17 -Wall -Wextra -pthread tests/pcm_queue_test.cpp -o "$out/pcm_queue_test"
"$out/pcm_queue_test"
"$out/dsp_frontend_test"
g++ -O2 -std=c++17 -Wall -Wextra -fPIC -shared tests/fake_rknn.cpp -o "$out/libfake_rknn.so"
g++ -O2 -std=c++17 -Wall -Wextra -pthread src/rknn_backend.cpp tests/rknn_backend_test.cpp -ldl -o "$out/rknn_backend_test"
"$out/rknn_backend_test" "$out/libfake_rknn.so"
g++ -O2 -std=c++17 -Wall -Wextra -pthread -Iinclude -Isrc -Ithird_party/nlohmann/include \
 src/c_api.cpp tests/c_api_stub.cpp tests/c_api_test.cpp -o "$out/c_api_test"
"$out/c_api_test"
g++ -O2 -std=c++17 -Wall -Wextra -pthread -Isrc -Ithird_party/nlohmann/include \
 tests/bank_registry_test.cpp -o "$out/bank_registry_test"
"$out/bank_registry_test"
g++ -O2 -std=c++17 -Wall -Wextra -pthread tests/rknn_workspace_test.cpp -o "$out/workspace_test"
"$out/workspace_test"
g++ -O2 -std=c++17 -Wall -Wextra -Isrc tests/reference_audio_test.cpp src/reference_audio.cpp -o "$out/reference_audio_test"
"$out/reference_audio_test"
g++ -O2 -std=c++17 -Wall -Wextra -Isrc tests/boundary_cleanup_test.cpp src/boundary_cleanup.cpp -o "$out/boundary_cleanup_test"
"$out/boundary_cleanup_test"
g++ -O2 -std=c++17 -Wall -Wextra -Isrc tests/capacity_planner_test.cpp src/capacity_planner.cpp -o "$out/capacity_planner_test"
"$out/capacity_planner_test"
g++ -O2 -std=c++17 -Wall -Wextra -Isrc tests/duration_test.cpp -o "$out/duration_test"
"$out/duration_test"
