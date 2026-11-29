#!/usr/bin/env python3
"""Upload onnx directory to Hugging Face with proxy support."""

import os
import sys
from pathlib import Path

# Set proxy
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"

try:
    from huggingface_hub import HfApi

    api = HfApi()

    repo_id = "rkingzhong/predictive-text"
    token = "***REMOVED_SECRET***"

    print(f"Uploading onnx/ to {repo_id}...")

    api.upload_folder(
        folder_path="onnx",
        repo_id=repo_id,
        repo_type="model",
        token=token,
        path_in_repo="onnx",
        commit_message="Upload ONNX models",
    )

    print(
        f"✅ Successfully uploaded to https://huggingface.co/{repo_id}/tree/main/onnx"
    )

except Exception as e:
    print(f"❌ Error: {e}")
    sys.exit(1)
