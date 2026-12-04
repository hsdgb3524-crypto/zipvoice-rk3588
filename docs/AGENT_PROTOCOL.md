# 常驻 JSONL 协议

`zipvoice_agent` 在 Linux 上从 stdin 逐行接收 UTF-8 JSON 对象，通过启动时保存的 stdout 文件描述符逐行返回 JSON。进程将常规 stdout 重定向至 stderr，避免运行库日志混入协议。空闲时阻塞等待输入，不主动推理。每行最多 1 MiB；超长行被丢弃并返回错误。每个请求可带任意 JSON `id`，响应原样回传；缺省为 `null`。

请求串行处理，必须等待当前请求结束再发送需要其结果的请求。`initialize` 每进程仅允许成功一次，避免同时驻留两个引擎；`shutdown` 释放引擎、回复后退出。音色变更使用配置命令。单条请求失败返回 `error` 事件，进程继续接收请求；管道关闭等协议输出错误则退出。

```jsonl
{"id":1,"op":"initialize","manifest":"/opt/zipvoice/manifest.json","voice":"speaker1","mode":"punctuation"}
{"id":2,"op":"info"}
{"id":3,"op":"configure","voice":"speaker2","mode":"fixed10"}
{"id":4,"op":"synthesize","text":"Hello world.","out":"/tmp/output.wav","speed":1.0,"seed":666}
{"id":5,"op":"shutdown"}
```

也可在初始化时直接指定参考音，避免先加载默认音色：

```jsonl
{"id":1,"op":"initialize","manifest":"/opt/zipvoice/manifest.json","mode":"punctuation","reference":{"audio":"/data/reference.wav","transcript":"The matching spoken words.","start_s":3.0,"duration_s":2.5}}
{"id":2,"op":"configure_reference","mode":"fixed10","reference":{"audio":"/data/other.wav","transcript":"Other matching words.","start_s":0,"duration_s":0}}
```

参考音使用单声道 24 kHz PCM16 或 float32 WAV。`start_s` 默认 0，`duration_s` 默认 0 表示取剩余部分，实际选段须为 2–5 秒。`voice` 和 `reference` 互斥。`mode` 为 `punctuation` 或 `fixed10`，参考音初始化和配置的默认值为 `punctuation`。

动态参考 manifest 启用 `reference_preparation` 时，SDK 在初次载入或切换参考音时分离人声，用离线 ASR 核验提交的 `transcript`。也可以省略该字段，由 SDK 比对处理前后的 ASR 并采用一致的转录。成功后可在 `info.reference.preparation` 查看转录、来源和处理耗时。`configure_reference` 返回错误时，上次成功配置仍可用于合成。使用普通 manifest 时，调用方需提供对应的转录。

`synthesize` 使用 SDK 默认四步，`speed` 默认 1、`seed` 默认 666。每段按顺序写入指定 WAV 后返回事件，例如：

```jsonl
{"id":4,"event":"segment","index":0,"text":"Hello world.","samples":24000,"sample_rate":24000}
{"id":4,"event":"complete","metrics":{}}
```

实际 `metrics` 为 SDK 返回的指标对象。PCM 通过 SDK 回调传到此程序并写入 WAV，stdout 只有 JSON 事件，不是音频流。遇到合成或写入异常时程序尝试结束 WAV 头并报告错误；输出文件可能只是部分音频。PCM 非有限值、写入或关闭失败及 RIFF 大小溢出均报告错误。

处理合成期间此单线程入口不会读取 stdin，所以不能通过同一 stdin 发送取消命令；需要线程取消时应直接集成 SDK 的线程安全取消 API。`info` 返回 `info` 事件；配置成功返回 `configured`，初始化成功返回 `initialized`，失败返回 `error` 和错误说明。
