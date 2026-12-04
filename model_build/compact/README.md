# Compact RK3588 模型构建复现说明

> 来源清单是 2026-11-12 对齐快照，供研究复现。576 后续候选仍在研究中，最终模型哈希与 manifest 模板待根任务验收后补充。源码草稿只收录 29 项代码、策略及原许可；5 项历史证据报告仅保留 SHA 引用，不包含其正文。

2026-11-12。本文及 `model_build_sources.json` 是独立交付准备材料；本轮只读取脚本、配置、报告和哈希，没有导出、编译或运行 NPU，也没有修改 `sdk_product`。本草稿采用恢复后的 SDK 基准源码 pin `c5ca9f1cbe94f8e2b16cf30ccd1a700fcc64bb7be158f8ce1aaed77e412436af`。

本文记录当前 accepted 十档库存与十一组 bank 的实际来源。旧 `sdk/model_build/fix_relpos.py` 是全展开 RELPOS 路径，不能代表当前 compact 图；应保留为历史材料，另按下述清单增加 `model_build/compact/`。以下命令供之后在独立工作目录复现，本轮没有执行。

## 1. 来源与工具版本

原工程：`<PROJECT_ROOT>`。accepted 库存根目录为其下 `research_20261109/bucket_expansion_full`，简称 `ROOT`；V2 冻结交付位于 `research_20261109/compact_relpos_opt_v2/delivery`。

上游 ZipVoice commit 为 `2f7326fbfe999a3ad179e3f1af82a424d4a62819`，在该 commit 上应用 `common.patch`、`zipformer.patch`。固定 checkpoint SHA256：

| 输入 | SHA256 |
|---|---|
| `model.safetensors` | `6a2580c60d47997be75e0b945740169efa2c151cb7f4f0c1b63ddd6ab76dd789` |
| `model.json` | `6aa1712ffa270a6f01885bdb51b2f466cf758e9489f62146faeb4113fc27dfaf` |
| `tokens.txt` | `ce98c1afc5f7a20c2484dffdd68a1fff0a4a2cc707328833750c4476c37cdbda` |
| `upstream.bundle` | `532a6e375fed7c7da4091cb8b4c705a5493c3a0e346711e19f7cd60cbbebce06` |

原始输入快照为 `PROJECT/model_sources/zipvoice_distill_20261107`；其 `manifest.json` 同时记录补丁、LICENSE 和上述输入哈希。JSON 清单保留了此 manifest，不能只保留脚本而省略来源记录。

本轮通过构建虚拟环境的发行包元数据读到：Python 3.10.22、rknn-toolkit2 2.3.2、torch 2.14.1+cpu、onnx 1.16.1、onnxruntime 1.17.3、numpy 1.26.4、safetensors 0.8.0。历史 RKNN 编译日志明确记录 toolkit 2.3.2；其他版本是本轮环境观测，并非补造的历史锁文件。板端已验记录为 RKNN Runtime 2.3.2、ORT 1.28.2/API23，和构建机 Python ORT 不是同一个组件。

冻结脚本的关键 SHA256：

| 脚本 | SHA256 |
|---|---|
| `export_masked.py` | `bf58d4df9da14a3d5b5c12c3541966e01df5dcf47b7a7d04c6c1278f55f89ac2` |
| `fold_shape_chain.py` | `02b044ca1d97af7f7695e8fb51ae9497e2701c43b6d6423d832cb1f451073174` |
| `fix_softplus.py` | `8a5f90e4f37a1aef5ab2b4d42b0a792bb46ffbe4b18b188804bbcc0944e3952a` |
| `rewrite_tiled.py` | `d8715d5e851fb74a8bf84776198f8331a400c4bff877e1b139ae3ebd60eec36b` |
| `rewrite_attention.py` | `e427dc3644268f52f33412530dd2025d311a0693e8fa1d726871bb92fb116b7d` |
| `build_pair_bank.py` | `5b28cbb301258b67b747f73f6373e35a22ab0b34f523d4f6adc7df283c13733b` |
| `compile_guarded.py` | `11238d6277e1597b5e93f81ad7f49177f72814de437783ef5fc0fc18cc66dcdd` |

V2 两份 rewrite 的工作副本与 `delivery/scripts/` 冻结副本逐字节一致；使用冻结副本作为包来源。完整工具、实际 compact 源图、原始 ONNX、oracle、pair 图及 RKNN 哈希见 `model_build_sources.json`，其中原始 ONNX/oracle 哈希来自冻结审计报告，compact 源图哈希为本轮直接读取文件计算。

## 2. 待加入包的精确清单

`model_build_sources.json.package_file_plan` 是机器可读的来源清单，每项含绝对来源、包内目标、SHA256、大小及是否收录；29 项源码和策略已复制核验，5 项历史报告只作 SHA 引用。目标均在 `model_build/compact/` 下：

| 包内位置 | 文件 |
|---|---|
| 根目录，可直接按现有 CLI 调用 | `export_masked.py`、`fold_shape_chain.py`、`fix_softplus.py`、`rewrite_tiled.py`、`rewrite_attention.py`、`build_pair_bank.py`、`compile_guarded.py`、`compile_variant.py`、`compile_shared.py` |
| 根目录，来源/策略记录 | `source_overrides.json`、`pair_policies.json`、`graph_tool_identity.json` |
| `upstream/` | `LICENSE`、`common.patch`、`zipformer.patch`、`upstream_commit.txt`、`manifest.json` |
| `reference_only/`，历史编排器 | `pipeline.py`、`build_private_pair.py` |
| `validation/` | `verify_pytorch_family.py`、`prepare_reused_buckets.py`、`validate_cpu.py`、`validate_board_parallel.py`、`validate_sdk_inventory.py`、`run_acceptance.py`、`compare_sdk_audio.py` |
| `validation/dependencies/` | `rknn_pool.py`、`validate_shared_board.py`、`compact_relpos_test_validate_board.py` |
| 仅 SHA 引用，不收录正文 | `torch_family_validation.json`、`MODEL_ALIGNMENT_20261112.md`、`acceptance_progress.json`、`sdk_inventory_validation.json`、`real_voice_audio_comparison.json` |

本说明和来源 JSON 也应进入最终包，分别命名 `model_build/compact/README.md`、`model_build/compact/model_build_sources.json`。本源码草稿已收录允许的代码、策略和原许可，历史报告正文未收录。

大体积输入另按 JSON 内的哈希提供或明确作为外部输入：`upstream.bundle`、checkpoint 三文件、十档原始 ONNX、十份 `oracle_cases.npz`。原始图可以从 checkpoint 重导，但要重跑原始图与 eager PyTorch 的一致性门禁；既有 oracle 不应被新的输出覆盖成“新 gold”。

`rewrite_attention.py` 直接导入 `rewrite_tiled.clean`，二者必须同目录。`build_pair_bank.py` 默认 helper 路径依赖原工程布局，扁平打包后必须显式传已有参数 `--helper-dir "$COMPACT"`。验证脚本的依赖已经列出，但其绝对导入路径还需要适配，不能因为文件齐全就声称移动目录后可直接运行。

## 3. accepted 图的逐桶参数

`--per-t` 的键是各层实际序列长度，不是仅最外层 bucket；每层模式也影响图结构。表中三列依次对应 B、B/2、B/4，格式为 `chunk/mode`。

| B | B 尺度 | B/2 尺度 | B/4 尺度 | 后续 attention |
|---:|---|---|---|---|
| 448 | 32/split | 16/split | 8/flat | `--restore-weights` |
| 512 | 16/split | 8/flat | 8/flat | `--restore-weights` |
| **576** | **16/split** | **8/flat** | **8/flat** | **跳过 rewrite_attention，保留原布局** |
| 640 | 32/split | 16/split | 8/flat | `--restore-weights` |
| 704 | 32/split | **16/flat** | 8/flat | `--restore-weights` |
| 768 | 48/split | 8/flat | 8/flat | `--restore-weights` |
| 832 | 32/split | 16/split | 8/flat | `--restore-weights` |
| 896 | 32/split | 16/split | 8/flat | `--restore-weights` |
| 960 | 32/split | **16/flat** | 8/flat | `--restore-weights` |
| 1024 | 32/split | 16/split | 8/flat | `--restore-weights` |

512、768 来自冻结 V2；704、960 来自 `bucket_ext_4/src`；其余新桶按 `ROOT/pipeline.py` 的分块参数生成。576 的 accepted 源不是 `sources/576/restore.onnx`，而是 `source_overrides.json` 指定的 `variants/576_k16/position.onnx`，SHA256 为 `1abb37f8760655c6c01b7638d4838f10581dd0e872c184250dec9af1e7eb15fa`。通用 576 K32 attention-restored、k32 candidate 和此前混合 bank 失败目录均不能作为 accepted 输入。

## 4. export → fold → softplus → compact

以下 shell 变量只是复现说明使用的路径变量，不是脚本新增参数。`COMPACT` 指完成上述复制后的工具目录；`OUT` 必须是独立、空的复现目录。原脚本拒绝覆盖部分已存在产物，不要向 accepted/canonical 目录输出。

```sh
PROJECT=<PROJECT_ROOT>
PY="$PROJECT/.venv-rknn/bin/python"
COMPACT=/path/to/model_build/compact
OUT=/path/to/independent_rebuild
B=832
mkdir -p "$OUT/$B"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2

"$PY" "$COMPACT/export_masked.py" "$B" "$OUT/$B/masked.onnx"
```

export 的真实接口只有 `<frames> <out.onnx>`。它固定读 `/tmp/ZipVoice`、`/tmp/zv_ckpt`，构造六输入 masked flow，替换上游 SwooshL/R ONNX 模块和静态 downsample，采用 opset 13、`dynamo=False`、`do_constant_folding=True`。该 Swoosh 模块转换属于 accepted 原始导出，不等于后述尚未合并的 Swoosh 图候选。

需在隔离复现环境把冻结 upstream commit、两份补丁和 checkpoint 放到上述固定路径；当前脚本没有 `--upstream`、`--checkpoint` 之类参数。不能在已有其他工作占用的 `/tmp/ZipVoice` 上盲目 apply 补丁或覆盖文件。

历史 pipeline 为 fold 生成独立临时路径并限制 ORT 线程，实际做法如下：

```sh
"$PY" - "$COMPACT/fold_shape_chain.py" "$OUT/$B/fold_shape_local.py" "$OUT/$B/fold_probe.onnx" <<'PY'
from pathlib import Path
import re, sys
source, output, scratch = map(Path, sys.argv[1:])
code = source.read_text().replace('TMP = "/tmp/_fold_probe.onnx"', 'TMP = ' + repr(str(scratch)))
code = re.sub(r'^(\s*)(\w+) = ort\.SessionOptions\(\)',
              lambda m: m.group(0) + '; ' + m.group(2) + '.intra_op_num_threads = 2',
              code, flags=re.M)
output.write_text(code)
PY
"$PY" "$OUT/$B/fold_shape_local.py" "$OUT/$B/masked.onnx" "$OUT/$B/folded.onnx" "$B"
"$PY" "$COMPACT/fix_softplus.py" "$OUT/$B/folded.onnx" "$OUT/$B/softplus.onnx" "$B"
```

fold 的现有接口是 `<in.onnx> <out.onnx> [TA] [--drop-vi]`，accepted pipeline 未传 `--drop-vi`。softplus 的接口是 `<in.onnx> <out.onnx> [TA]`；它把 `Where(Equal(sp,inf),u,sp)` 改成稳定表达式 `Relu(u)+Log(1+Exp(-Abs(u)))`，并处理 `Max(0,x)`。该脚本会打印其 CPU 检查结果，但最终通过与否仍应由后续明确的 JSON 门禁判断，不能只依赖进程退出码。

832 的真实 compact 命令示例：

```sh
"$PY" "$COMPACT/rewrite_tiled.py" "$OUT/832/softplus.onnx" "$OUT/832/position.onnx" \
  --per-t '{"832":[32,"split"],"416":[16,"split"],"208":[8,"flat"]}'
"$PY" "$COMPACT/rewrite_attention.py" "$OUT/832/position.onnx" "$OUT/832/restore.onnx" --restore-weights
```

576 例外的真实命令：

```sh
"$PY" "$COMPACT/rewrite_tiled.py" "$OUT/576/softplus.onnx" "$OUT/576/position.onnx" \
  --per-t '{"576":[16,"split"],"288":[8,"flat"],"144":[8,"flat"]}'
# accepted 576 到此为止，不调用 rewrite_attention.py。
```

`rewrite_tiled.py` 还支持 `--chunk`、`--mode {pad,flat,split}`，但复现本库存必须使用表中完整 `--per-t`。它要求 16 个 RELPOS 图模式、静态 T、T 可整除 chunk，并输出 `.rewrite.json`；attention 脚本保留行 Softmax 公式，使用 accepted 的 `--restore-weights`。这不是降低 Euler 步数、删 attention 或更改 padding mask 的方法。

## 5. compact → bank → RKNN

bank 准备器把静态 Slice 无穷边界换成实际尺寸、删除精确 identity Slice，统一大型公共矩阵的内容哈希名称，保留每桶位置表与其他私有参数；输入仍为六个，输出一个。它要求每桶 16 个具名 tiled RELPOS 表，并检查两个图的共享矩阵内容哈希集合一致。

标准配对为 448/704、512/768、640/832、640/896、704/896、704/960、768/1024。标准布局的逻辑共享 FP16 参数量为 224.9296875 MiB、282 个矩阵。另四组 **512/704、576/768、576/832、768/960** 必须采用私有 attention 策略：

- 真实参数 `--private-node-pattern '(self_attn|nonlin_attention)'`。
- `--expected-shared-fp16-mib 193.6796875`，170 个共享矩阵。
- 每桶额外保留 31.25 MiB 逻辑 FP16 attention 参数；必须使用该 pair 自己的 consumer overrides，不能拿通用 `buckets/B/consumer_B.rknn` 与私有 donor 混配。

每组建立 `sources.json`：键为字符串 bucket，值为该桶 compact 源图路径；除 576 使用 `position.onnx` 外均使用 `restore.onnx`。JSON 中相对路径相对 sources.json 所在目录解析。

标准 512/768 组示例：

```sh
# sources.512_768.json 已按上述格式写入两份 compact 源图路径。
"$PY" "$COMPACT/build_pair_bank.py" --sources-json "$OUT/sources.512_768.json" \
  --buckets 512 768 --out-dir "$OUT/pair_512_768" --helper-dir "$COMPACT" \
  --expected-shared-fp16-mib 224.9296875
```

私有 attention 576/768 组示例：

```sh
"$PY" "$COMPACT/build_pair_bank.py" --sources-json "$OUT/sources.576_768.json" \
  --buckets 576 768 --out-dir "$OUT/pair_576_768" --helper-dir "$COMPACT" \
  --private-node-pattern '(self_attn|nonlin_attention)' --expected-shared-fp16-mib 193.6796875
```

它输出 `compact_bankB.onnx`、`compact_bank_donor.onnx`、`compact_bank.prepare.json`。使用同一组准备出来的图编译 donor 与两个消费者：

```sh
PAIR="$OUT/pair_576_768"
"$PY" "$COMPACT/compile_guarded.py" "$PAIR/compact_bank576.onnx" "$PAIR/consumer_576.rknn" --slave
"$PY" "$COMPACT/compile_guarded.py" "$PAIR/compact_bank768.onnx" "$PAIR/consumer_768.rknn" --slave
"$PY" "$COMPACT/compile_guarded.py" "$PAIR/compact_bank_donor.onnx" "$PAIR/compact_bank_donor.rknn"
```

固定编译配置为 rk3588、optimization_level=3、single_core_mode=true、enable_flash_attention=false、remove_reshape=false、compress_weight=false、model_pruning=false、do_quantization=false；只有 `--slave` 消费者额外设置 `remove_weight=true`。donor 和 standalone 不能加 `--slave`。这是 FP16 部署路径，不是 INT8 decoder 量化。

`compile_guarded.py` 真实接口是 `<source> <output> [--slave]`，拒绝覆盖输出，记录编译前后 source SHA 与最终模型 SHA。其入口通过 `systemd-run --user --scope` 限制 MemoryHigh=5G、MemoryMax=6G、MemorySwapMax=2G，开始时需超过 5.5 GiB MemAvailable。它依赖构建机 user systemd/cgroup；不要在不具备该能力的机器上假定已有跳过参数。历史 `compile_shared.py` 有同样编译配置但无 cgroup 包装，需 >6 GiB 可用内存，并非默认无条件替代品。私有 pair 原始 build state 的 compiler identity 和完整命令也已记录到 JSON。

一般 standalone 用该桶 canonical `compact_bankB.onnx` 调用 `compile_guarded.py`，不加 `--slave`。但 accepted 的 **512、768 standalone 是复用的冻结 V2 历史产物**，来源为未做 bank 前缀的 restore 图，不能把新编出的 bank 图文件宣称为同一历史字节：

```sh
"$PY" "$COMPACT/compile_variant.py" "$OUT/512/restore.onnx" "$OUT/512/standalone_512.rknn" --single --opt 3
"$PY" "$COMPACT/compile_variant.py" "$OUT/768/restore.onnx" "$OUT/768/standalone_768.rknn" --single --opt 3
# 不传 --compress。
```

历史 selected SHA 分别为 `843599bebace3943613cb151c6f22f13166a1b0484b600254722ace71b3d122c`、`0869005bb3fe47026a1fc14956b544e3ea2f8f66e588c4f404610846b43cb376`。其他桶及十一组 donor/consumer 的 accepted SHA 均在 JSON。构建配置和输入固定不等于已经证明跨环境 RKNN 二进制逐字节可重现；重新构建后必须报告自己的哈希并重验，而不是沿用历史 accepted 标签。

## 6. 一致性与验收链

已有 `torch_family_validation.json` 核对十档 × 三个存储输入，共 30 cases，原始 masked/folded/softplus ONNX 对同一冻结 eager PyTorch flow 的有效前缀相对 RMSE 全部 <1e-5；报告 `passed=true`、输入/源码前后 `unchanged=true`。每个 case 的有效长度从连续二值 `pad_mask` 取得，并与存在的 `T_val` 核对。该证据支持所测 decoder 图的数值一致性，不是任意输入的数学证明，也不覆盖完整 TTS 听感或逐样本官方 PCM 一致。

现有验收按层推进：

1. 原始 ONNX 对 eager PyTorch：`verify_pytorch_family.py`，原历史布局无参数入口。
2. compact FP32 对原始 ONNX：`validate_cpu.py B`，包含单步、同输入 teacher velocity 和四步 Euler；有效区域门限 <1e-5，输出 `buckets/B/fp32_validation.json`。
3. 板端 standalone：`validate_board_parallel.py --bucket B --canonical-output`；原始 oracle 的已用门限是 cosine≥.999、relative_rmse<.05，另外保存各核心四步参考与并发结果。
4. 板端共享：`validate_board_parallel.py --pair A B --canonical-output`；使用配套 donor/consumer，对同桶、同 case、同核心 standalone 参考逐字节比较，并覆盖混合桶并发。
5. SDK 库存切换与真实参考音：`validate_sdk_inventory.py`、`run_acceptance.py` 及 `compare_sdk_audio.py`；确认实际 active bank、hash、失败回滚和同语段同核心音频，而非只看清单开关。

这些是现有工具的真实调用形式，不是本轮执行记录。`--canonical-output` 会写 canonical 结果；复现时须先复制到独立、布局正确的验证树，不能直接对当前 accepted ROOT 重跑。板端工具当前还读 `root/oracles/B.npz`、`buckets/B/fp16_reference.npz` 和原始 capture 路径，依赖清单和 JSON 内的原始 oracle SHA 不能省略。

576 的 Demo 第九段 T=571 已观察到跨核波形差异，共享与独立模型都存在；accepted 音频比较采用“相同语段、相同核心”的严格 PCM 比较，不把不同轮次恰好分配到不同核心的 WAV 当作应该逐字节相等。新 TTS 产品的速度、边界处理和人听质量仍由产品验收另行判断。

这里的构建流程针对 FP16 NPU decoder。产品的 CPU encoder/vocoder ONNX 由产品 manifest 单独固定，不通过这些 decoder 脚本重编译；不能把 30-case decoder 证据扩写为完整 SDK 与官方前处理、分段、随机数或 PCM 的全面相同。

## 7. 可搬迁性与未合并候选

直接可指定源/输出路径的工具已在上文给出真实参数。需要后续显式 CLI 路径输入才能成为完整可搬迁工具的部分如下，本轮未实施：

| 工具 | 当前限制 | 需参数化的路径 |
|---|---|---|
| `export_masked.py` | 固定 `/tmp/ZipVoice`、`/tmp/zv_ckpt` | upstream checkout、checkpoint 目录 |
| `fold_shape_chain.py` | 固定 `/tmp/_fold_probe.onnx` | scratch 路径；历史 pipeline 用局部副本处理 |
| `build_pair_bank.py` | 默认 helper 相对原工程布局 | 已有 `--helper-dir` 可解决，包内显式传值 |
| `build_private_pair.py` | TOOLS 从脚本原目录推导 | bank builder 路径；已有 `--compiler` 仅解决编译器路径 |
| `pipeline.py` | ROOT/PROJECT、虚拟环境、库存、V2/V3/EXT、checkpoint 路径固定或推导 | project/root/python/tools/input/output 根路径 |
| validators | ROOT 推导、板端 `<BOARD_ROOT>` import、oracle/capture 固定 | 模型/oracle/capture 根目录与依赖路径 |

因此 `reference_only/` 编排器用于保留真实历史命令和 identity 检查逻辑，扁平包中不直接运行。本文没有发明它们尚不支持的 `--project-root`、`--checkpoint` 等接口。

`research_20261109/swoosh_share_merge` 下的 `rewrite_swoosh_pfx.py`、`build_bank_swoosh.py` 和其模型属于更晚 Swoosh 图候选，**没有合并到本说明的 accepted 十桶/十一组库存**；不加入 accepted source map，不用其 SHA 替换 `ROOT/release` 当前模型。`ROOT/candidates`、通用 576 restore、失败混合 bank 同样单列为候选/诊断来源。最终选择必须由根任务明确更新验收与发布清单，不能由时间更新或文件名推断。
