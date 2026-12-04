# 部署模型与清单

运行时清单将 SDK 与部署方准备的模型、词表、声纹和 RKNN 运行库关联。资产项包含 `path` 和小写 `sha256`，相对路径以清单目录为基准。RKNN 驱动由目标系统提供，`rknn_library` 指向匹配的用户态运行库。

## 复用已验收的板端目录

`api/pack_bundle.py` 接受具有 `config/manifest.dynamic.punctuation.json` 和 `config/manifest.dynamic.fixed10.json` 的运行目录。它从两份清单收集模型和声纹，以及 `dynamic/bin`、`dynamic/lib`、`lib` 的运行组件。供打包的资产使用包内相对路径，打包后以 `release.json` 保存文件大小和校验值。

## 为独立模型生成清单

先准备经过板端校验的 FP16 RKNN 桶、CPU encoder 的模型目录、Vocos ONNX 和声纹描述。声纹描述为 JSON 数组，每项提供 `id`、`audio`、`transcript` 和 `pair_verified`。`pair_verified` 表示参考音与转录已匹配。

```sh
python3 tools/import_inventory.py \
  --registry /path/to/bucket_inventory/registry.json \
  --model-package /path/to/encoder_package \
  --vocoder /path/to/vocos_24khz.onnx \
  --voices /path/to/voices.json \
  --output /path/to/manifest.json
```

运行时按完整的桶集合匹配 `weight_donors`。每个共享组合需要配套编译并实际验证的 donor 与 consumer。独立桶路径使用完整权重。启用自动转录时，`reference_preparation` 需提供 Sherpa-ONNX C 库、分离模型、识别模型和识别词表。其余配置由调用者提供与参考片段匹配的转录。

模型改写与编译脚本见[紧凑 RELPOS 研究快照](../model_build/compact/README.md)。其中登记的 2026-11-12 来源记录用于复现实验版本。部署使用经本机验收的对应 RKNN 资产与清单。
