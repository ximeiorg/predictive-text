# 项目进度

## 已完成

### 数据准备
- [x] 语料清洗流程 (data/cleaned/all_cleaned.txt)
- [x] BPE 词表训练脚本 (scripts/analyze_and_prune_vocab.py)
- [x] 词表剪枝: 12000 → 5000, 过滤纯标点多字组合
- [x] 最长匹配优先编码: 多字 token 优先匹配, ASCII 逐字符编码
- [x] 跳过不在词表的字符, 训练数据零 UNK
- [x] 生成数据: vocab.json (5002), train.bin (2.6B tokens), val.bin (141M tokens)

### 训练
- [x] 训练脚本: src/train.py, 支持 --prepare-vocab 和 --use-prepared-data
- [x] Decoder-Only Transformer 模型 (三档: small / base / large)
- [x] GPU 支持 (PyTorch CUDA 13.0 + UV_NO_SYNC)
- [x] small 模型训练完成 (10M 参数, Top-3: 48.68%)

### 推理
- [x] 交互式推理: src/inference.py
- [x] IME 评估脚本: scripts/evaluate_suggest.py（整词口径）

### 导出
- [x] ONNX 导出脚本: scripts/export_onnx.py
- [x] INT8 动态量化 (52% 压缩: 39MB → 19MB)
- [x] 修复导出验证逻辑: 移除 EOS token 后再预测

### 分析
- [x] ONNX INT8 量化对齐验证 (Top-5 匹配率 100%)
- [x] 长尾联想弱的原因分析
  - 问题：训练数据覆盖不足，长尾上下文组合（如"今天天气"）在 Wikipedia 语料中极少
  - 验证：模型确实在使用上下文（单字预测 vs 完整上下文预测 Overlap: 0/5）
  - 非模型问题：模型架构正确，只是缺少特定组合的训练数据

## 2026-12-02 脚本清理：39 → 12

删掉 27 个历史脚本，保留当前管线在用的 12 个（`scripts/` 下）：

| 保留 | 用途 |
|---|---|
| prepare_novel_data.py | 小说 → 语料 |
| build_word_data.py | 14k 整词词表 + 训练数据 |
| prepare_lccc_data.py | 混入口语语料 |
| export_onnx.py | ONNX 导出（fp32 + int8） |
| verify_mnn.py | 校验 MNN 与 ONNX 一致 |
| evaluate_suggest.py | 核心评测（整词联想命中） |
| attrib_error.py | 误差归因 |
| audit_corpus.py | 语料体检（本次补了 argparse） |
| analyze_and_prune_vocab.py | BPE 基线管线 |
| compare_pt_onnx.py | PyTorch/ONNX logits 对齐 |
| eval_breakdown.py | 按目标词长拆解 |
| evaluate_chat.py | 唯一的口语域评测 |

删除的三类：
- **坏掉**：`analyze_and_prune_vocab_orig.py`（SyntaxError）、`clean_data.py` / `diagnose.py` /
  `evaluate_ime.py` / `test_fix.py`（引用已不存在的 `WikipediaDataset`）
- **废弃路线**：`export_ncnn.py` / `quant_ncnn_int8.py`（ncnn 换成了 MNN）、`build_ngram.py`（ngram 方向已否定）
- **重复/一次性**：读日志 5 个（analyze_ckpt/run/training、inspect_tb、print_stats）、
  检查词表 4 个、旧数据流程 6 个、旧导出/验证 3 个、compare_models、eval_length_bias

同步修正文档里指向已删脚本的 8 处命令（README 目录结构、evaluation/optimization/training/
mobile_deployment 指南），README 目录结构改为列真实的 12 个脚本。
备份在 `/tmp/scripts_removed_20261202.tar.gz`；git 侧 `git checkout HEAD -- scripts/xxx.py` 可恢复。

## 2026-12-02 配置重整：只保留 small / base / large

- 问题：`config.yaml` 累积到 8 个档位（`base` 同时是「共享默认」和「档位」、`small`、`medium`、
  `word`、`large`、`word40`、`word_small`、`word67`），命名一半按任务类型一半按参数量；
  `MODEL_SIZES` 里没有 `word*`，传错档位名时 `ConfigManager` 会静默回落默认配置，训完才发现结构不对
- 重构：
  - 共享默认从 `base` 改名为 `defaults`，`base` 回归纯档位
  - 三档结构参数（vocab/dim/heads/layers/ffn/seq）各自写全，改一档不影响别的档；
    `defaults` 只放特殊 token、loss 策略、数据路径、训练超参默认值
  - 未知档位名直接 `ValueError` 并列出可用档位，不再静默降级
  - 三档统一 14k 整词词表、`seq=64`，仅容量不同：small 12.5M / base 22.9M / large 67.4M
- 同步文档：`docs/model_sizes.md` 重写（原文档的 tiny/medium 档位、推理速度、内存占用全是
  编造数据，已全部换成实测参数与体积）；README 配置表、训练命令、模型对比段（标注为旧 token 级口径）；
  optimization / training / evaluation 指南里的 `--model-size tiny|medium|word` 全部改正
- `config_cont.yaml`（续训失败实验的临时配置）已标注废弃
- 验证：三档 `list_model_sizes()` 正常；`small` 冒烟训练 3 步通过；
  传 `word40` / `word` / `medium` / `defaults` 均报明确错误

## 2026-12-02 发布 small-v2（12.5M，14k 整词词表）

- `config.yaml` 新增 `word_small`：14k 词表 / 384 维 / 4 头 / 4 层 / FFN 1536，参数 12.46M
- 38000 步 ≈ 1 epoch，lr 8e-4，warmup 1200，最终 val/loss **4.7936**（base-v2 4.6364）
- 同一 holdout / 6000 样本：Top-1 **20.73%**、Top-5 **36.78%**、MRR 0.2661、下一字 41.95%、覆盖率 92.18%
  - base-v2（22.9M）为 22.50 / 39.32 / 0.2876 / 44.77 → 参数少 45%，Top-5 只低 2.5 点
  - 上一代 8k 词表（19.8M）为 17.30 / 31.22 / 0.2236 / 36.20 → 参数少 37% 反而高 5.6 点
- 导出并上传 https://modelscope.cn/models/bikeand/predictive-text-small-v2 （285MB / 12 文件）
  - PyTorch 47.5MB、ONNX 47.9MB / int8 27.6MB、MNN fp32 68.2 / fp16 34.2 / int8 32.7 / int4 26.8MB
- 坑：zsh 不会对未加引号的变量做分词，`$opts` 里的多个 MNNConvert 参数会被当成一个，
  导致量化静默失效（int8/int4 与 fp32 同体积 71.5MB）；必须逐条写全或 `${=opts}`

## 2026-12-02 发布 base-v2（14k 整词词表）

- 模型：22.9M 参数（与 base 22.98M 同档，不是 10M 的 small），5 层 / 512 / 8 头 / FFN 2048，
  14,000 词表（3818 单字 + 10182 词）；embedding 7.17M 占 1/3，是词表扩大的代价
- 评测（同一 holdout、6000 词边界样本）：Top-1 22.50%、Top-5 39.32%、MRR 0.2876、
  下一字命中 44.77%、词表覆盖率 92.18%（上一版 8k 词表为 17.30 / 31.22 / 0.2236 / 36.20 / 87.55）
- 导出三种格式并上传 https://modelscope.cn/models/bikeand/predictive-text-base-v2 ：
  - `pytorch/model.pt`（原版 checkpoint）、`pytorch/config.json`
  - `onnx/model.onnx` + `.data`（fp32）、`onnx/model_int8_dynamic.onnx`
  - `mnn/model_fp32.mnn` / `model_fp16.mnn` / `model_int8.mnn` / `model_int4.mnn`
- MNN 转换命令（MNNConvert 3.4.1）：
  `MNNConvert -f ONNX --modelFile onnx/model.onnx --MNNModel out.mnn --weightQuantBits 8 --weightQuantAsymmetric`
- 新增 `scripts/verify_mnn.py`：比对 MNN 与 ONNX 的末位 logits。
  fp32 偏差 1e-5、fp16 0.006、int8 0.116、int4 1.77，Top-5 依次 5/5、5/5、5/5、4–5/5
- 注意：MNN 会把共享的词嵌入/输出层各存一份，fp32 `.mnn` 比 `.onnx` 大约 30MB

## 下一步

- 优先扩容量 / 加训练步数：误差归因（`scripts/attrib_error.py`）显示瓶颈在 2 字词
  （占 45.7% 样本、Top-5 仅 22.96%）与中频词（词表排名 500 以后腰斩），
  不是数据洁净度问题；train/val 差距小，属于拟合不充分
- `large` 档尚未训练，可作效果上限参考（fp32 257MB，不上手机）
- 可选：混合聊天 / 口语语料，解决「网文训练 → 口语输入」的迁移损失
- 补各档在 mobile 端的实测推理耗时

