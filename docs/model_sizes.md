# 模型尺寸配置

三档容量：`small` / `base` / `large`，定义在项目根目录 `config.yaml`。
三档共用同一份 **14k 整词词表**与语料，只换容量，因此效果可直接横向对比。

```bash
# 查看当前档位与参数量
uv run python -c "from src.config import list_model_sizes; list_model_sizes()"

# 直接用训练脚本列出
uv run src/train.py --list-sizes
```

---

## 三档对比

| 档位 | 结构 dim / 头 / 层 / FFN | 参数 | fp32 |
|---|---|---:|---:|
| **small** | 384 / 4 / 4 / 1536 | **12.5M** | 47.5 MB |
| **base**（默认） | 512 / 8 / 5 / 2048 | **22.9M** | 87.4 MB |
| **large** | 768 / 12 / 8 / 3072 | **67.4M** | 257 MB |

序列长度统一 `seq=64`（词级 64 个 token ≈ 96 字上文），RoPE 位置编码，embedding 与输出层权重共享。

### 部署体积（实测）

| 档位 | PyTorch | ONNX fp32 | ONNX int8 | MNN fp16 | MNN int8 | MNN int4 |
|---|---:|---:|---:|---:|---:|---:|
| small | 47.5 MB | 47.9 MB | 27.6 MB | 34.2 MB | 32.7 MB | **26.8 MB** |
| base | 87.4 MB | 87.8 MB | 42.7 MB | 57.6 MB | 49.6 MB | **38.7 MB** |
| large | 257 MB | — | — | — | — | — |

MNN fp32 反而比 ONNX 大（base 档 115 MB），因为 MNN 不合并共享权重，tied embedding 会存两份。
量化偏差（同一输入下末位 logits 与 fp32 的最大差）：fp16 约 0.006、int8 约 0.11–0.12、int4 约 1.8–2.5，
Top-5 与 fp32 基本一致（int4 偶有候选换序）。

---

## 效果（同一 holdout，6000 个词边界样本）

| 指标 | small 12.5M | base 22.9M |
|---|---:|---:|
| Top-1 | 20.73% | 22.50% |
| Top-3 | 31.33% | 33.87% |
| Top-5 | 36.78% | 39.32% |
| 部分命中 | 40.47% | 43.25% |
| MRR | 0.2661 | 0.2876 |
| 下一字命中 | 41.95% | 44.77% |
| 词表覆盖率 | 92.18% | 92.18% |
| val/loss | 4.7936 | 4.6364 |

`large` 尚未训练，无数据。按容量外推，预计 Top-5 在 42–45% 区间，但需实测确认。

---

## 训练

三档共用一套启动参数，只换 `--model-size`：

```bash
# small（约 3 小时 / 1 epoch，显存 ~6.4GB）
uv run src/train.py --model-size small \
    --data-dir data_novel_word14 --use-prepared-data --stride 64 \
    --batch-size 384 --accumulate-grad-batches 2 \
    --max-steps 38000 --num-workers 6 --limit-val-batches 200 \
    --output-dir output_small

# base（约 3.5 小时 / 1 epoch，显存 ~7.9GB）
uv run src/train.py --model-size base \
    --data-dir data_novel_word14 --use-prepared-data --stride 64 \
    --batch-size 384 --accumulate-grad-batches 2 \
    --max-steps 38000 --num-workers 6 --limit-val-batches 200 \
    --output-dir output_base

# large（micro-batch 只能 256，配累积 3 凑等效 768）
uv run src/train.py --model-size large \
    --data-dir data_novel_word14 --use-prepared-data --stride 64 \
    --batch-size 256 --accumulate-grad-batches 3 \
    --max-steps 38000 --num-workers 6 --limit-val-batches 200 \
    --output-dir output_large
```

**为什么要控制 batch**：14k 词表下 logits 张量是 `batch × 64 × 14000 × 4B`，
batch 768 会到 2.75 GB，16GB 卡直接 OOM。所以 micro-batch 压在 384（large 压到 256），
用梯度累积凑等效批大小。

**38300 步 ≈ 1 epoch**（29.19M 训练样本 / 768 等效批）。

---

## 导出

```bash
# ONNX（fp32 + int8 动态量化）
uv run python scripts/export_onnx.py \
    --checkpoint output_base/base/logs/version_0/checkpoints/final.pt \
    --output-dir build/base/onnx --vocab-path data_novel_word14/vocab.json --quant int8

# ONNX → MNN（fp16 / int8 / int4 权重量化）
MNNConvert -f ONNX --modelFile build/base/onnx/model.onnx \
    -MNNModel build/base/mnn/model_fp16.mnn --fp16 --bizCode xime
MNNConvert -f ONNX --modelFile build/base/onnx/model.onnx \
    -MNNModel build/base/mnn/model_int8.mnn --weightQuantBits 8 --weightQuantAsymmetric --bizCode xime
MNNConvert -f ONNX --modelFile build/base/onnx/model.onnx \
    -MNNModel build/base/mnn/model_int4.mnn --weightQuantBits 4 --weightQuantAsymmetric --bizCode xime

# 校验 MNN 与 ONNX 输出一致
uv run --with mnn --with onnxruntime python scripts/verify_mnn.py \
    --onnx build/base/onnx/model.onnx \
    --mnn build/base/mnn/model_int8.mnn --vocab data_novel_word14/vocab.json
```

---

## 怎么选

| 场景 | 选择 |
|---|---|
| 手机端、追求体积 | **small**（int4 26.8 MB / fp16 34.2 MB） |
| 手机高端、要效果 | **base**（int4 38.7 MB） |
| PC / 服务器 / 效果上限参考 | **large**（257 MB，不上手机） |

小模型相对大模型的损失集中在长尾词（词表排名 6000 以后）和 2 字词上，
Top-1 差距（1.8 个点）比 Top-5 差距（2.5 个点）小，实际体验差别不如数字明显。

---

## 已发布模型

| 档位 | ModelScope | 说明 |
|---|---|---|
| small | [predictive-text-small-v2](https://modelscope.cn/models/bikeand/predictive-text-small-v2) | 12.5M，三种格式 |
| base | [predictive-text-base-v2](https://modelscope.cn/models/bikeand/predictive-text-base-v2) | 22.9M，三种格式 |
| large | — | 未训练 |

---

## 常见问题

**Q: 改了 `config.yaml` 里某一档会影响其他档吗？**
不会。结构参数（`vocab_size` / `hidden_dim` / `num_heads` / `num_layers` / `ffn_dim` / `max_seq_len`）
在每档里都显式写全。`defaults` 只放与容量无关的通用项（特殊 token、loss 策略、数据路径、训练超参默认值）。

**Q: 传了不存在的档位名会怎样？**
直接报错并列出可用档位，不会静默回落到默认配置：

```
ValueError: 未定义的模型档位 'word40'，可用档位: small, base, large
```

**Q: 早期的 medium / word / word67 等配置去哪了？**
已在整理中删除。它们训出的模型仍可正常加载（checkpoint 内自带完整结构），
复现具体配置请查 `git log -p config.yaml`。

**Q: 想加第四档怎么办？**
在 `config.yaml` 里加一个 key，把六个结构参数写全，`list_model_sizes()` 会自动列出来。
