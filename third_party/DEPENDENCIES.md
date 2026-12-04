# 第三方依赖来源与完整性

文件来自下列官方固定 tag 原始 URL；SHA-256 为下载字节的本地计算值，不是上游签名。下载方式：Windows PowerShell `Invoke-WebRequest -Uri <URL> -OutFile <path>`；复核：`Get-FileHash -Algorithm SHA256 <path>`。未下载模型权重或运行库。

RKNN 头文件来自 Toolkit2 v2.3.2；运行需另配目标架构的兼容 librknnrt 和驱动。RKNN 仓库 LICENSE 及头文件原始声明均随附，不能仅凭仓库声明推定额外再分发权利。

ONNX Runtime 头文件为 v1.23.2（ORT_API_VERSION 23），与所述板端 runtime 1.28.2 是不同版本；意图请求较旧 API，实际目标库、ABI、架构、加载与模型算子兼容性须在板端验证；这里未验证该环境。无需假定两者同版本。

nlohmann/json v3.11.3 为单头文件；utf8proc v2.10.0 的 `utf8proc.c` 包含 `utf8proc_data.c`，编译时勿将 data 文件另编译成第二个目标。相关许可证应随分发保留。

| 文件 | SHA-256 | 官方来源 |
|---|---|---|
| `rknn/rknn_api.h` | `c48e11a6f41b451a5fd1e4ad774ea60252d3d94f78bee9b21ea3d21b21deba9a` | https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v2.3.2/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h |
| `rknn/LICENSE` | `d846f57d942c7dfdca7b8b54f9e8bb39e1e226790dc4f5ee205d6fd678961720` | https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v2.3.2/LICENSE |
| `onnxruntime/include/onnxruntime_c_api.h` | `71125e66180a991d65c9bdbad4aa20daaa1f7a48c7a5c0fa5f18f250ac839a02` | https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_c_api.h |
| `onnxruntime/include/onnxruntime_cxx_api.h` | `08ae3698d11d90590a0a777ad97e58172b8735fcbe27edcc8a7b94aa018e5de9` | https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_cxx_api.h |
| `onnxruntime/include/onnxruntime_cxx_inline.h` | `226f883503ade7299f9474018a070dc94091c1541bcc6d419599eea0c2ee578e` | https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_cxx_inline.h |
| `onnxruntime/include/onnxruntime_float16.h` | `6c4db3d1954b266c4febe413351af86cac922e3448538e7e452e51d646e56a4a` | https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_float16.h |
| `onnxruntime/LICENSE` | `2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c` | https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/LICENSE |
| `nlohmann/include/nlohmann/json.hpp` | `9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6` | https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp |
| `nlohmann/LICENSE.MIT` | `86b998c792894ccb911a1cb7994f7a9652894e7a094c0b5e45be2f553f45cf14` | https://raw.githubusercontent.com/nlohmann/json/v3.11.3/LICENSE.MIT |
| `utf8proc/utf8proc.h` | `d947b38124a9f218631b537dd7a367f6a2a6a992c72caa46b3f3e7c81e6138ee` | https://raw.githubusercontent.com/JuliaStrings/utf8proc/v2.10.0/utf8proc.h |
| `utf8proc/utf8proc.c` | `1f36d14e69e4a5f0658635496f5a9b1f76c418dc36841d2c39d61ab61a258c5d` | https://raw.githubusercontent.com/JuliaStrings/utf8proc/v2.10.0/utf8proc.c |
| `utf8proc/utf8proc_data.c` | `6aa28d305d65af54260a3521278715c49c4e2445c9c017e8ebf38da3735422e5` | https://raw.githubusercontent.com/JuliaStrings/utf8proc/v2.10.0/utf8proc_data.c |
| `utf8proc/LICENSE.md` | `3b510150d34f248a221bb88e1d811238d6c6c18b51231822c42974c39bb07256` | https://raw.githubusercontent.com/JuliaStrings/utf8proc/v2.10.0/LICENSE.md |
| `picosha2/picosha2.h` | `b13c180161ffac8d0adc81e033e493c409457c4d1258ab9781ac80579ba3bdd8` | https://raw.githubusercontent.com/okdshin/PicoSHA2/v1.0.1/picosha2.h |
| `picosha2/LICENSE` | `6c30eb1f37554ec4199cb82a8c86d9e7a852da78a757832bebb03ac9ddc44ff1` | https://raw.githubusercontent.com/okdshin/PicoSHA2/v1.0.1/LICENSE |
| `onnxruntime/include/onnxruntime_ep_c_api.h` | `b92778f50c36ecdf53d0344e0129a78b306afed653f81bba8a9597e3e6e9546f` | https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_ep_c_api.h |

参考音准备功能使用 `sherpa_onnx/c-api.h`，运行库由部署清单指定。原许可证保存在 `sherpa_onnx/LICENSE`。头文件 SHA-256 为 `5698f38ba09ad2bdf085c56a6cbbd7741acf15e25f4ce5c7097b9702cadf437f`。
