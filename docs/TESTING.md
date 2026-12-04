# CPU/fake test scope

Configure CMake with an existing, absolute `ORT_LIBRARY` for the build architecture. The complete SDK links that external library; the test suite does not load a real model or initialize RKNN hardware.

```sh
cmake -S . -B build -DORT_LIBRARY=/absolute/path/to/libonnxruntime.so -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

The 12 CTest names are `reference_audio`, `boundary_cleanup`, `capacity_planner`, `duration`, `bank_registry`, `core`, `pool_switch`, `pcm_queue`, `dsp_frontend`, `c_api`, `fake_rknn`, and `workspace_reuse`.

`reference_audio_test` generates temporary WAV data, `dsp_frontend_test` generates temporary token/lexicon data, and `fake_rknn` loads the fake shared library built by CMake. No recorded audio, transcript dataset, `.f32` oracle or RKNN/ONNX asset is required. Assertions are explicitly enabled for the CMake test targets.

These checks cover CPU behavior and fake backend faults. They do not establish target-board speed, real NPU correctness, model quality or listening acceptance. Those require an external validated model manifest and separate device testing.

## 板端验证

2026-11-20 在 Orange Pi 5 Max 上使用当时的 FP16 部署模型验收了 HTTP 接口。完整 WAV、分块 PCM、上传参考音合成均通过。同一实例在参考音请求结束后恢复默认声纹，输出 PCM 与初始样本逐字节一致。并发合成请求返回 HTTP 429。

| 实测请求 | 音频时长 | RTF | 首次交付 PCM |
| --- | ---: | ---: | ---: |
| 预设声纹 WAV | 6.71 秒 | 0.494 | SDK 回调 3.12 秒 |
| 预设声纹 HTTP PCM 流 | 20.13 秒 | 0.425 | HTTP 客户端 3.26 秒 |
| 2 秒参考音 WAV | 6.43 秒 | 0.473 | — |

RTF 为合成耗时与新生成音频时长之比。流式行使用 HTTP 请求墙钟时间；两条 WAV 行使用 SDK 合成计时。参考准备与模型切换的耗时另计。
