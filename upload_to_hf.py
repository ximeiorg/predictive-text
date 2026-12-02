#!/usr/bin/env python3
"""Upload onnx directory to Hugging Face.

Token 从环境变量读取，不要写进代码：

    export HF_TOKEN=hf_xxx
    python upload_to_hf.py

需要代理时设置 HTTP_PROXY / HTTPS_PROXY（默认 127.0.0.1:7897）。
"""

import os
import sys

# 代理：未设置时才用默认值
os.environ.setdefault("HTTP_PROXY", "http://127.0.0.1:7897")
os.environ.setdefault("HTTPS_PROXY", "http://127.0.0.1:7897")

REPO_ID = os.environ.get("HF_REPO_ID", "rkingzhong/predictive-text")


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("❌ 未设置 HF_TOKEN，请先 export HF_TOKEN=hf_xxx")
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("❌ 缺少依赖：pip install huggingface_hub")
        return 1

    api = HfApi()
    print(f"Uploading onnx/ to {REPO_ID}...")
    api.upload_folder(
        folder_path="onnx",
        repo_id=REPO_ID,
        repo_type="model",
        token=token,
        path_in_repo="onnx",
        commit_message="Upload ONNX models",
    )
    print(f"✅ Successfully uploaded to https://huggingface.co/{REPO_ID}/tree/main/onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
