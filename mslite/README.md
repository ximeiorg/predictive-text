# MindSpore Lite 导出产物（HarmonyOS 智能联想）

由 `convert.sh` 从 `output/small/best_model.pt` 导出，2026-10-24 实测验证。

| 文件 | 大小 | 精度（vs onnxruntime FP32 参考） | 用途 |
|------|------|------|------|
| small_fp32.ms | 45M | maxdiff 1e-4，cosine 1.0 | 基准/最高保真 |
| small_fp16.ms | 23M | maxdiff 0.007，cosine 1.0 | 体积与精度折中 |
| small_w8.ms | 13M | maxdiff 0.2，cosine 0.99998，top-5 与 fp32 全重合 | **推荐上架**（对标安卓 int8 动态量化 17M） |

## 复现步骤

```bash
# 1. 下载端侧工具包（含 converter_lite + runtime）
# https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.10.0/MindSporeLite/lite/release/linux/x86_64/mindspore-lite-2.10.0-linux-x64.tar.gz
MS=/path/to/mindspore-lite-2.10.0-linux-x64 ./mslite/convert.sh small
# base 模型: ./mslite/convert.sh base
```

## 三个必须知道的坑（实测结论，MS Lite 2.10.0）

1. **Gather 索引 int64→int32 自动降采样是坏的**：转换器默认把 int64 输入降为
   int32，运行时 Gather 输出混入全零行/错行。必须 `--inputDataType=INT64`
   保留 int64 输入，端侧灌数据也用 int64。
2. **masked_fill(Where) 掩码跑不起来**：`Where(Equal(tril,0), -inf, x)` 图式
   NNACL Where kernel 直接失败（ret 137）。导出前把掩码改成加性：
   `causal = (tril(ones)-1) * 1e4`，`scores = scores + causal`（见
   export_ms_friendly.py 的 MSFriendlyWrapper）。
3. **fp16 序列化别用 1e9 掩码常数**：1e9 在 fp16 溢出为 inf，
   `(1-1)*inf = NaN` 全图污染。用 1e4（fp32 下 exp(-1e4) 同样下溢为 0，
   数学等价）。

另：onnxruntime 的 int8 动态量化 ONNX（DynamicQuantizeLinear/MatMulInteger）
不被转换器支持，华为侧量化走 converter 权重量化（quant.cfg，WEIGHT_QUANT
bit8）替代。

## 验证

`verify_mstest.c` 用 runtime C API 加载 .ms → Resize [1,seq] → 推理 → 与
onnxruntime 参考 logits 比对 maxdiff/cosine。编译：

```bash
gcc -O2 verify_mstest.c -I$MS/runtime $MS/runtime/third_party/glog/libmindspore_glog.so.0 \
  -L$MS/runtime/lib -lmindspore-lite -lm -o mstest
LD_LIBRARY_PATH=$MS/runtime/lib:$MS/runtime/third_party/glog \
  ./mstest small_w8.ms input.bin 8 ref.bin r 8192
# 参数: 模型 输入(int64 raw) seq 参考输出(float32 raw) r=resize 词表大小 [输出导出路径]
```

注意：converter_lite 单拷出来不行，必须用完整解包目录并设 LD_LIBRARY_PATH
（依赖 runtime/lib 与 runtime/third_party/glog）。
