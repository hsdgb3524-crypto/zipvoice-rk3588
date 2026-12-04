# ZipVoice RK3588 SDK

在 RK3588 上运行 ZipVoice 语音合成和参考音克隆。项目提供 C++17 SDK、C ABI、命令行工具、常驻 JSONL agent，以及可直接返回 WAV 或逐段 PCM 的 HTTP API。

SDK 在 CPU 上执行文本编码、声码器和音频后处理。三个 NPU 核并行执行四步 FP16 解码，结果按原文顺序交付。`fixed10` 选用一个桶，`punctuation` 可按实际参考帧数选用匹配的共享权重组合。

## 在开发板上启动 API

若已有经过验收的 ZipVoice 板端模型及运行库目录，可以从本项目生成可迁移的运行目录。打包工具校验模型 SHA-256，并在同一文件系统上复用现有模型数据。

```sh
python3 api/pack_bundle.py \
  --source /path/to/current-board-bundle \
  --output ./zipvoice-runtime
cd zipvoice-runtime
./bin/run_api
```

服务就绪后，从另一终端调用。

```sh
curl -fsS http://127.0.0.1:8787/healthz
curl -fsS http://127.0.0.1:8787/v1/audio/speech \
  -H 'Content-Type: application/json' \
  --data '{"input":"清晨的河岸还十分安静。"}' \
  -o speech.wav
```

接口支持预设声纹、2–5 秒参考片段、流式 PCM、局域网 Bearer 鉴权和 systemd 用户服务。[API 参数与部署说明](api/README.md)

## 从源码构建

需要 Linux、CMake 3.16+、支持 C++17 的编译器以及与目标架构匹配的 ONNX Runtime 共享库。随附的 ORT 头文件要求 API 23。HTTP 层使用 Python 3.8+ 标准库。

```sh
export ORT_LIBRARY=/absolute/path/to/libonnxruntime.so
bash tools/build_native.sh
```

该命令构建 SDK 和 CLI，并执行 12 项 CPU 与模拟 RKNN 测试。将编译出的 SDK 与现有模型清单组合，可在 RK3588 上直接启动 HTTP 服务。

```sh
./bin/run_api --sdk-library "$PWD/build/libzipvoice_rknn.so" \
  --manifest /path/to/manifest.json
```

模型、运行库和参考音由部署方提供。清单定义独立桶、共享权重组合、系数、声纹及可选的 ASR 组件。模型与运行库的准备方式见[模型配置](docs/MODELS.md)。

## 开发与验收

- C/C++ 调用接口位于 [`include/`](include/)，CLI 与 JSONL 协议见[命令行说明](docs/AGENT_PROTOCOL.md)。
- GitHub Actions 运行 Linux 构建、CPU 与模拟 RKNN 测试，以及 Python 和 shell 启动入口检查。[测试范围](docs/TESTING.md)
- Orange Pi 5 Max 上实测通过 WAV、分块 PCM 和上传参考音。一次完整 WAV 请求的 RTF 为 0.494，流式长文本约 3.26 秒收到首批 PCM。[板端验证](docs/TESTING.md#板端验证)

## 开源协议与模型权重声明

- 本仓库源码采用 **[Apache-2.0](LICENSE)** 协议开源，第三方依赖及版权声明见 [NOTICE](NOTICE) 与 [LICENSE_STATUS.md](LICENSE_STATUS.md)。
- 本仓库**不包含**任何模型权重、参考音频或闭源运行库（`librknnrt.so` 等）。上游 ZipVoice 预训练基模权重遵循 **CC-BY-NC（非商业）** 协议，本仓库的 Apache-2.0 授权仅适用于源码本身；如需商业使用，请自行准备合规权重并遵守各模型与运行库对应许可。
