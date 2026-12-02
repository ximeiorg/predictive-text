# Predictive Text

轻量级中文预测性文本输入模型，基于 Transformer 架构，支持 ONNX 部署。

> 这是为 [https://github.com/ximeiorg/Xime](https://github.com/ximeiorg/Xime) 项目准备的联想词预测模型。

## 预训练模型

| 模型 | 大小 | 下载 |
|------|------|------|
| **base-v2** | 23M 参数 / 14k 整词词表 | [ModelScope](https://www.modelscope.cn/models/bikeand/predictive-text-base-v2) |
| **small-v2** | 12.5M 参数 / 14k 整词词表 | [ModelScope](https://www.modelscope.cn/models/bikeand/predictive-text-small-v2) |
| **base** | 23M 参数 | [ModelScope](https://www.modelscope.cn/models/bikeand/predictive-text-base) |
| **small** | 10M 参数 | [ModelScope](https://www.modelscope.cn/models/bikeand/predictive-text-small) |

## 功能特性

- 支持多种模型尺寸（small/base/large）
- 基于 `label.txt` 常用汉字表的词表剪枝，小参数模型也能有效收敛
- 训练时自动忽略句中逗号/顿号的 loss，避免模型偏好预测标点
- ONNX 导出与量化（INT8）
- 动态序列长度，无需填充

## 快速开始

```bash
# 安装依赖
uv sync

# 1. 准备数据：BPE 训练 → 频率分析 → label.txt 过滤剪枝 → tokenize
uv run python scripts/analyze_and_prune_vocab.py

# 2. 训练模型
uv run src/train.py --model-size small --use-prepared-data

# 3. 导出 ONNX (float32 + INT8)
uv run scripts/export_onnx.py --model-size small
```

## 数据集

| 目录 | 说明 |
|------|------|
| `data_novel_word/` | **整词联想版**：jieba 整词词表 8000（2818 单字 + 5178 完整词），318.3M 训练 tokens，另留 158k 行两模型都没训过的中立评测文本 |
| `data_novel_mix/` | 可选：小说 85% + LCCC 口语对话 15%，365.7M 训练 tokens，词表与 `data_novel_big` 一致 |
| `data_novel_big/` | 纯小说语料（1200 MB → 305.9M tokens），BPE 词表，对照组 |
| `data_novel/` | 初版小说语料（400 MB → 98.8M tokens） |
| `data/` | 旧语料（问答 + 酒店点评），句子不连贯，已弃用 |
| `rawdata/` | 原始 JSONL/CSV 素材 |

语料以小说为底座，再掺 15% 的口语对话（LCCC，微博多轮）：纯小说训练出的模型会输出
「冷哼一声」「嘴角勾起」这类小说腔，而输入法的真实输入是短消息和聊天。实测纯小说模型
在口语域 Top-5 只有 25.7%，远低于小说域的 47.8%。

重建语料：

```bash
# 1. 小说 → 语料 + 词表（自动识别 GBK/UTF-16，过滤广告与章节标题）
uv run scripts/prepare_novel_data.py \
  --novel-dir "/run/media/kkch/JN/小说合集（5.37GB）" \
  --output-dir data_novel_big --max-mb 1200 \
  --initial-vocab-size 12000 --target-vocab-size 8000

# 2. 按比例混入口语，并复用同一份词表 tokenize（--reuse-vocab 保证 checkpoint 兼容）
uv run scripts/prepare_lccc_data.py \
  --lccc _data_ext/lccc_base_train.jsonl.gz \
  --novel-corpus data_novel_big/cache/corpus.txt \
  --output-dir data_novel_mix --chat-ratio 0.15 \
  --reuse-vocab data_novel_big/vocab.json
```

训练（三档共用一套参数，只换 `--model-size`，详见 [模型尺寸配置](docs/model_sizes.md)）：

```bash
uv run src/train.py --model-size base --data-dir data_novel_word14 \
  --use-prepared-data --stride 64 --batch-size 384 --accumulate-grad-batches 2 \
  --max-steps 38000 --num-workers 6 --limit-val-batches 200
```

评测：`scripts/evaluate_suggest.py`（整词联想，与词表无关）与 `scripts/evaluate_chat.py`（LCCC 口语集）。

### 训练配方要点

| 项 | 值 | 原因 |
|---|---|---|
| `focal_loss_gamma` | 0 | focal 会压低高频词梯度，候选分布变平、Top-1 上不去 |
| `punct_loss_weight` | 0.1 | 逗号占语料 7.5%，等权训练会让 `，` 长期霸占候选首位 |
| `tail_loss_weight` | 2.0 / len 16 | 只加权光标附近的位置，对齐联想场景 |
| `dropout` | 0.05 | 10–20M 模型在此数据量下属欠拟合，正则不宜过强 |

### 联想对齐：`word` 模型（整词词表 + 末位加权）

BPE 词表里的 token 经常是**词的碎片**（`受 → 不了`、`的 → 的时候`），模型预测得再准，
候选栏给用户的也不是一个完整词。而且训练对随机 64 个位置一视同仁，但输入法只在
**光标所在的最后一个位置**取候选。为此新增一条独立管线：

```bash
# 1. jieba 挖词 → 整词词表 + 最长匹配 tokenize + 中立评测文本
uv run scripts/build_word_data.py \
  --corpus data_novel_big/cache/corpus.txt \
  --output-dir data_novel_word --vocab-size 8000 --exclude-old-val

# 2. 训练（当前三档 small/base/large 都走这条管线，last_pos_weight 6.0 已写进 defaults）
uv run src/train.py --model-size base --data-dir data_novel_word14 \
  --use-prepared-data --stride 64 --num-workers 6 --max-steps 38000

# 3. 词表无关的评测：在真实词边界切上下文，检查下一个完整词是否进候选前 5
uv run scripts/evaluate_suggest.py \
  --checkpoint output_word/word/logs/version_0/checkpoints/final.pt \
  --vocab-path data_novel_word/vocab.json \
  --holdout data_novel_word/neutral_holdout.txt --max-samples 6000
```

- `last_pos_weight`：按位置做平方斜坡，末位权重是首位的 6 倍，并归一化到均值 1（不改变 lr 尺度）。
  旧配置 `tail_loss_weight` 是给最后 16 位统一加 2 倍，仍有一半梯度花在补完当前词上。
- `evaluate_suggest.py` 比较的是**解码后的字符串**而非 token id，因此不同词表的模型可以直接对比；
  同时输出「目标词在词表中的覆盖率」（词表里没有的词，模型永远给不出来）和「下一字命中」
  （与词表粒度完全无关）。`--exclude-old-val` 让中立评测文本对两个模型都是未见数据。

对照结果（同一份 158k 行中立文本、6000 个词边界样本，候选 = 5 个完整词）：

| 指标 | 旧 medium（BPE 词表，17.4k 步） | 新 word（整词，8k 步） |
|---|---|---|
| Top-1 | 10.48% | **17.07%** |
| Top-3 | 16.90% | **26.25%** |
| Top-5 | 20.57% | **30.93%** |
| 下一字命中（词表无关） | 28.23% | **36.23%** |
| MRR | 0.1413 | **0.2213** |
| 目标词在词表中的覆盖率 | 82.25% | **89.47%** |

新模型只用了不到一半的训练步数。注意 token 级 `val/acc_top5` 与这里的整词 Top-5
不是同一个口径：前者会把「猜中标点」「猜中子词碎片」也算命中，虚高约 20 个点。

## 对齐模型
对齐脚本
```shell
 uv run python scripts/compare_pt_onnx.py
```

## 联想预测示例

使用训练好的模型进行联想预测：

### small (10M，旧 token 级 8k 词表)

```
  今天天气 -> 晴 | 预 | 很 | 真 | 怎么样
  我们一起去 -> 看 | 看看 | 找 | 公园 | 做
  我觉得 -> 这 | 你 | 自己 | 我 | 这个
  明天早上 -> 点 | 起来 | 就 | 起 | 来
  我在北京 -> 做 | 吃 | 旅行 | 读 | 的
```

### base (23M，旧 token 级 8k 词表)

```
  今天天气 -> 之 | 下 | 是 | 明 | 天
  我们一起去 -> 打 | 工 | 是 | 必然 | 的
  我觉得 -> 很 | 明 | 智 | 是 | 正确
  明天早上 -> 上 | 班 | 了 | 是 | 真的
  我在北京 -> 都 | 练 | 马 | 师 | 的
  正在吃饭 -> 的时候 | ， | 我 | 也 | 在
```

## 模型对比（历史：旧 token 级口径）

> 下表是早期 BPE/token 级模型的结果，Top-5 会把「猜中标点」「猜中词的碎片」也算命中，
> 与现行整词口径不可直接比较（虚高约 20 个点）。现行三档的整词评测见
> [模型尺寸配置](docs/model_sizes.md) 与各 ModelScope 模型卡。

| 指标 | small (10M) | base (23M) | 提升 |
|------|:-----------:|:----------:|:----:|
| Perplexity | 96.84 | **31.09** | -68% |
| **Top-1** | 29.78% | **39.02%** | **+9.2pp** |
| **Top-3** | 40.74% | **53.40%** | **+12.7pp** |
| **Top-5** | 45.76% | **60.02%** | **+14.3pp** |
| **Top-10** | 52.36% | **67.54%** | **+15.2pp** |
| 评分 | 23.3/100 | **40.5/100** | +17.2 |

base 相对 small：参数量翻倍（10M → 23M），Top-1 提升 9 个百分点，Top-5 提升 14 个百分点。  
评测基于 5000 条验证集采样，详见 `output/benchmark/compare_base_rope_vs_no_rope.md`。

## 词表剪枝流程

BPE 词表（~12000）对中文会产生大量低效的字节级碎片 token。
使用 `label.txt` 常见汉字表 + 频率分析做剪枝：

1. 训练标准 BPE tokenizer（12000 词表）
2. 采样 30% 语料统计每个 token 频次
3. 分类：
   - 单字在 `label.txt` 中 → 保留
   - 单字不在 `label.txt` 中 → 丢弃（覆盖率 < 0.2%）
   - 多字组合 → 按频率排序保留 top-N
4. 输出 `data/vocab.json`（~8000 词表）+ `data/train.bin` + `data/val.bin`

## 标点 loss 控制

训练时 `WikipediaDataset` 自动检测词表中的标点符号（`，、；：。！？·～—…（）【】《》""''「」『』` 等），
将其 loss 乘以 0.1 降低权重，减少标点对联想词的干扰。

## 模型配置

只有三档，定义在 `config.yaml`，共用同一份 14k 整词词表与语料，只换容量：

| 名称 | vocab | dim | heads | layers | ffn | seq | 参数量 | float32 |
|------|-------|-----|-------|--------|-----|-----|--------|---------|
| **small** | 14000 | 384 | 4 | 4 | 1536 | 64 | 12.5M | 47.5 MB |
| **base**（默认） | 14000 | 512 | 8 | 5 | 2048 | 64 | 22.9M | 87.4 MB |
| **large** | 14000 | 768 | 12 | 8 | 3072 | 64 | 67.4M | 257 MB |

结构参数每档写全、互不影响；`defaults` 段只放通用项（特殊 token、loss 策略、数据路径）。
传入不存在的档位名会直接报错，不再静默回落。详见 [模型尺寸配置](docs/model_sizes.md)。

## 目录结构

```
├── src/
│   ├── train.py                # 训练脚本
│   ├── inference.py            # 推理脚本
│   ├── inference_candidate.py  # 联想词推理
│   ├── evaluate.py             # 训练侧评估（token 级）
│   ├── config.py               # 配置定义
│   └── model/                  # 模型实现
├── scripts/
│   ├── prepare_novel_data.py   # 小说 TXT → 语料
│   ├── build_word_data.py      # jieba 挖词 → 14k 整词词表 + 训练数据
│   ├── prepare_lccc_data.py    # 混入口语对话语料
│   ├── analyze_and_prune_vocab.py  # BPE 词表分析+剪枝（早期基线管线）
│   ├── export_onnx.py          # ONNX 导出（float32 + INT8 动态量化）
│   ├── verify_mnn.py           # 校验 MNN 与 ONNX 输出一致
│   ├── evaluate_suggest.py     # 核心评测：整词联想命中（与词表无关）
│   ├── eval_breakdown.py       # 按目标词长拆解命中率与覆盖率
│   ├── attrib_error.py         # 误差归因：长尾 / 上下文 / 词表外
│   ├── evaluate_chat.py        # LCCC 口语域评测
│   ├── audit_corpus.py         # 语料质量体检
│   └── compare_pt_onnx.py      # PyTorch 与 ONNX 的 logits 对齐
├── config.yaml           # 三档配置：small / base / large
├── data_novel_word14/    # 当前使用的 14k 整词语料
├── output/               # 训练输出
├── label.txt             # 常用汉字表（BPE 词表剪枝用）
└── mobile/               # 导出的 ONNX / MNN 模型
```

## 文档

- [训练指南](docs/training_guide.md)
- [模型尺寸配置](docs/model_sizes.md)
- [移动端部署](docs/mobile_deployment.md)
- [优化指南](docs/optimization_guide.md)
- [评估指南](docs/evaluation_guide.md)

## License

CC BY-NC-SA
