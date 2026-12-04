# ZipVoice RK3588 HTTP API

服务在 RK3588 的 aarch64 Linux 上运行。运行目录由 C++ SDK、RKNN 运行库、模型、共享权重、参考音准备模型和预设声纹组成。启动入口使用 Python 3.8 及以上版本的标准库。

```sh
./bin/run_api
```

默认监听 `127.0.0.1:8787`。模型初始化后，`GET /healthz` 返回 `ready`。`GET /v1/voices` 返回已配置声纹。`./bin/install_api_service` 将当前包注册为 systemd 用户服务并启动。用 `systemctl --user status zipvoice-api` 查看状态。

从源码构建时，用 `--sdk-library /path/to/libzipvoice_rknn.so` 和 `--manifest /path/to/manifest.json` 指定运行入口。依赖库可通过系统库搜索路径或 `LD_LIBRARY_PATH` 提供。

## 合成

```sh
curl --fail --silent --show-error http://127.0.0.1:8787/v1/audio/speech \
  -H 'Content-Type: application/json' \
  --data '{"input":"清晨的河岸还十分安静。"}' \
  -o speech.wav
```

`POST /v1/audio/speech` 接受 UTF-8 JSON。`input` 为必填文本。`voice` 省略时使用启动默认声纹。`mode` 可选 `punctuation` 或 `fixed10`，`speed` 取值 0.5–2，`seed` 默认为 666。`model` 省略时使用 `zipvoice-rknn`。完整音频响应带有 `X-Audio-RTF` 和 `X-Audio-TTFT-Ms`。

`response_format` 默认为 `wav`。传入 `"response_format":"pcm","stream":true` 时，服务按 SDK 回调顺序分块输出单声道、24 kHz、有符号 16 位小端 PCM。HTTP 分块由客户端库解包。流式合成出错时，连接提前结束，客户端应丢弃截断流。一个请求占用引擎期间，新合成请求收到 HTTP 429。

## 参考音克隆

`reference` 可随合成请求发送。其 `wav_base64` 是单声道 24 kHz PCM16 或 float32 WAV 的标准 Base64。`start_s` 默认为 0，`duration_s` 接受 2–5 秒，省略或填 0 时使用从起点到音频结尾的内容。配置了 `reference_preparation` 时，省略 `transcript` 会调用 ASR。采用普通模型清单时，`transcript` 为必填。`voice` 和 `reference` 二选一。

## 网络与部署

可用 `ZIPVOICE_HOST` 与 `ZIPVOICE_PORT` 选择监听地址。绑定到局域网时设置 `ZIPVOICE_API_KEY`，调用方发送 `Authorization: Bearer <token>`。用户服务从 `~/.config/zipvoice-api/server.env` 读取这些环境变量。该文件只需当前用户可读。API 提供 HTTP，可通过 SSH 转发访问。

包可以整目录复制到新位置。用以下命令校验包内模型、运行时和清单文件。

```sh
python3 api/pack_bundle.py --verify .
```

若拿到的是 API 文件包，可用板端已有的动态 SDK 生成完整目录。

```sh
python3 api/pack_bundle.py --source /path/to/current/bundle --output /path/to/ZipVoice_API_RK3588
```
