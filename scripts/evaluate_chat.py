"""在 LCCC 口语验证集上评测下一词预测（Top-K / MRR）。

用途：小说验证集只能说明模型像不像小说，看不到"口语域"的好坏。这个脚本从
LCCC valid 里取对话，随机切一刀，用前半段当上下文预测下一个词，衡量模型对
短消息语感的掌握程度。

用法:
    uv run scripts/evaluate_chat.py --checkpoint output/medium/logs/version_0/checkpoints/last.ckpt \
        --vocab-path data_novel_mix/vocab.json --max-samples 20000
"""

import argparse
import gzip
import importlib.util
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ModelConfig  # noqa: E402
from src.data.dataset import load_vocab  # noqa: E402
from src.model.transformer import create_model  # noqa: E402


def load_cleaner():
    """复用混合语料脚本里的清洗逻辑，保证与训练数据同分布。"""
    spec = importlib.util.spec_from_file_location(
        "prepare_lccc_data", "scripts/prepare_lccc_data.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model(checkpoint: str, device):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hp = ck.get("hyper_parameters") or {}
    raw = hp.get("model_config") or ck.get("config")
    cfg = raw if isinstance(raw, ModelConfig) else ModelConfig.from_dict(raw)
    sd = ck.get("state_dict", ck.get("model_state_dict", ck))
    sd = {k.replace("model.", "", 1): v for k, v in sd.items() if k.startswith("model.")}
    model = create_model(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[warn] missing={missing[:3]} unexpected={unexpected[:3]}")
    return model.to(device).eval(), cfg


def build_samples(lccc_valid: Path, tokenizer, max_samples: int, seed: int = 42):
    pl = load_cleaner()
    rng = random.Random(seed)
    samples = []
    with gzip.open(lccc_valid, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                dialog = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(dialog, list):
                continue
            utts = [pl.clean_utterance(u) for u in dialog if isinstance(u, str)]
            utts = [u for u in utts if u]
            if len(utts) < 2:
                continue
            text = pl.join_utterances(utts)
            if not pl.accept(text):
                continue
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) < 6:
                continue
            cut = rng.randint(3, len(ids) - 1)
            ctx = ids[max(0, cut - 64):cut]
            samples.append((ctx, ids[cut], text))
            if len(samples) >= max_samples:
                break
    return samples


@torch.no_grad()
def evaluate(model, cfg, samples, tokenizer, device, batch_size=256):
    model.eval()
    n = c1 = c3 = c5 = 0
    rr = []
    shown = 0
    for i in range(0, len(samples), batch_size):
        chunk = samples[i:i + batch_size]
        maxlen = max(len(c) for c, _, _ in chunk)
        pad = cfg.pad_token_id
        ids = torch.full((len(chunk), maxlen), pad, dtype=torch.long, device=device)
        for j, (ctx, _, _) in enumerate(chunk):
            ids[j, maxlen - len(ctx):] = torch.tensor(ctx, dtype=torch.long, device=device)
        logits = model(ids)["logits"][:, -1, :]
        probs = F.softmax(logits, dim=-1)
        top = torch.topk(probs, 5, dim=-1).indices

        for j, (_, label, text) in enumerate(chunk):
            rank = (top[j] == label).nonzero(as_tuple=True)[0]
            n += 1
            if len(rank):
                r = rank[0].item() + 1
                rr.append(1.0 / r)
                c1 += r == 1
                c3 += r <= 3
                c5 += r <= 5
            else:
                rr.append(0.0)
            if shown < 8:
                ctx_text = tokenizer.decode(chunk[j][0][-12:])
                cands = [tokenizer.id_to_token(t) for t in top[j].tolist()]
                gold = tokenizer.id_to_token(label)
                if shown < 4:
                    print(f"  …{ctx_text} → 候选{cands} | 原句下一词: {gold}")
                shown += 1

    return {
        "samples": n,
        "top1": c1 / n if n else 0,
        "top3": c3 / n if n else 0,
        "top5": c5 / n if n else 0,
        "mrr": sum(rr) / len(rr) if rr else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vocab-path", default="data_novel_mix/vocab.json")
    ap.add_argument("--lccc-valid", default="_data_ext/lccc_base_valid.jsonl.gz")
    ap.add_argument("--max-samples", type=int, default=20000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output", default=None, help="结果 JSON 输出路径")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    model, cfg = load_model(args.checkpoint, device)
    tokenizer = load_vocab(args.vocab_path)
    print(f"模型: {args.checkpoint} | 参数 {model.count_parameters()/1e6:.2f}M | 词表 {tokenizer.vocab_size}")

    samples = build_samples(Path(args.lccc_valid), tokenizer, args.max_samples)
    print(f"口语验证样本: {len(samples):,}\n\n示例:")
    m = evaluate(model, cfg, samples, tokenizer, device)

    print(f"\n口语域（LCCC valid, {m['samples']:,} 样本）:")
    print(f"  Top-1: {m['top1']*100:.2f}%  Top-3: {m['top3']*100:.2f}%  "
          f"Top-5: {m['top5']*100:.2f}%  MRR: {m['mrr']:.4f}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2, ensure_ascii=False)
        print(f"结果已保存: {args.output}")


if __name__ == "__main__":
    main()
