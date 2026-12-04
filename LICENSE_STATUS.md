# Project Licensing & Third-Party Notices

This repository's original source code (C++17 SDK, C ABI, CLI tools, HTTP API server, and RK3588 graph/build scripts) is licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Third-Party Code

- Third-party headers and sources under `third_party/` retain their original copyright notices and licenses (see [third_party/DEPENDENCIES.md](third_party/DEPENDENCIES.md)):
  - `third_party/sherpa_onnx/`: Apache-2.0
  - `third_party/onnxruntime/`, `third_party/nlohmann/`, `third_party/utf8proc/`, `third_party/picosha2/`: MIT
  - `third_party/rknn/`: Rockchip Electronics Co., Ltd. Copyright Statement (proprietary; not governed by Apache-2.0)
- Upstream ZipVoice patches and provenance under `model_build/compact/upstream/` retain the upstream Apache-2.0 license.

## Model Weights & Runtime Binaries (Excluded)

This repository contains **source code only**. Model weights (`.rknn`, `.onnx`, `.safetensors`), reference audio/transcripts, and binary runtimes (`librknnrt.so`, `libonnxruntime.so`, `libsherpa-onnx-c-api.so`) are **not** included.

- **ZipVoice pre-trained weights** (upstream `k2-fsa/ZipVoice`, trained on Emilia) are licensed under **CC-BY-NC** (non-commercial). The Apache-2.0 license of this repository applies strictly to the source code and does **not** grant commercial rights to upstream CC-BY-NC weights.
- **Vocos** (MIT), **UVR-MDX-Net** (MIT), and **SenseVoice** (FunASR Model License) weights are likewise obtained and governed independently by deployers.
