#!/bin/bash
# MindSpore Lite 转换管线：PyTorch checkpoint → 加性掩码 ONNX → .ms
# 前置: 下载端侧工具包 https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.10.0/MindSporeLite/lite/release/linux/x86_64/mindspore-lite-2.10.0-linux-x64.tar.gz
#       解压后 MS=解压目录; 项目 venv 内需 torch/onnx/onnxruntime
set -e
MS=${MS:?请设置 MS 为 mindspore-lite 解压目录}
SIZE=${1:-small}
CKPT=${2:-output/$SIZE/best_model.pt}
export LD_LIBRARY_PATH=$MS/runtime/lib:$MS/tools/converter/lib:$LD_LIBRARY_PATH

python mslite/export_ms_friendly.py "$CKPT" /tmp/mslite_onnx_$SIZE

OUT=mslite
for v in fp32 fp16 w8; do
  case $v in
    fp32) OPT="";;
    fp16) OPT="--fp16=on";;
    w8)   OPT="--configFile=mslite/quant.cfg";;
  esac
  $MS/tools/converter/converter/converter_lite --fmk=ONNX \
    --modelFile=/tmp/mslite_onnx_$SIZE/model_add.onnx \
    --outputFile=$OUT/${SIZE}_${v} --inputDataType=INT64 $OPT
done
ls -lh $OUT/${SIZE}_*.ms
