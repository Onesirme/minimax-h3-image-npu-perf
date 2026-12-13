# v0.8 单图分析与改进

基线为 101ac58，TP2、0 个文本层卸载，输入视觉模块按需加载。无探针的基线两轮均值 14.826 秒，本次三轮均值 14.282 秒，单图端到端耗时下降 3.67%。两组只覆盖两个公开提示词。没有达到 20% 的版本更新目标或 10 秒/张，保留在 v0.8 实验分支。

| 无探针 | zh4k-001 秒 | zh4k-002 秒 | 平均延迟秒 | 平均引擎秒 |
| --- | ---: | ---: | ---: | ---: |
| [第 1 轮](single8/run1-c1/README.md) | 14.368 | 14.206 | 14.287 | 13.975 |
| [第 2 轮](single8/run2-c1/README.md) | 14.370 | 14.212 | 14.291 | 13.990 |
| [第 3 轮](single8/run3-c1/README.md) | 14.202 | 14.332 | 14.267 | 13.980 |

平均引擎时间 13.982 秒。两颗 die 的 HBM 最高采样值分别为 62.91 和 62.63 GiB，约每 2 秒采一次。六张结果与原版同题 RGB 摘要一致，未测本次官方 CLIPScore。降到 10 秒还需减少 30.0% 的单图时间。

优化后的三轮 AIPerf 运行只保留常规 npu-smi 采样。日志时间戳截断至整秒，采样周期约 2.36 秒。选取每个请求开始后 0.4 秒至结束前 1 秒内的采样，合计 32 个点，两个 die 的 AI Core 均显示 100%。该统计只覆盖请求内部，不能与包含边界的原版细粒度采样直接比较。

## 先定位，再改动

1. [原始服务的阶段耗时与 AI Core 利用率](prof8/README.md)。请求解析后，按种子在 CPU 生成噪声，TP2 编码文本并准备位置表。DiT 进行 6 步去噪，每步通过 50 个主干层，随后更新潜变量。VAE 在双 die 分块解码并合并，最后编码 PNG，通过 Base64 返回。去噪占原始请求约 91%。
2. [QKV 与 MLP 双流对照](pipe8/README.md)。只采用 QKV 四块。按 256 行对齐，本块投影完成后独立流做 Q/K RMSNorm 与旋转，主流继续投影。每块只写自己的行区间。异常和正常返回都等待独立流。
3. [Attention 头分组](head8/README.md)。无明显提升，维持 28 头原始调用。
4. [直接缩短归约](gate8/README.md) 有数值差异，改用 [紧凑读写与原宽度求和](pad8/README.md)。门控残差按 BF16 舍入，再按原顺序做 FP32 归约。
5. [回归与边界验证](checks/README.md)。

## 复测

服务器的原版目录为 wave8，新代码为 wave8single。测试时保持同一容器，使用两条公开 4096×4096 样例、引导系数 1、6 步、CPU generator、单图无损 PNG。AIPerf 0.14.0 在预热后对每组发送两条请求，客户端时间戳和 CSV 均值交叉校验。下列命令使用新输出目录。

```bash
cd /workspace/h3-eval
bash bench6.sh compare_base wave8single 0 H3_QKV_PIPE=0 H3_GATE_PAD=0 BENCH_C=1,1,1 >compare_base.log 2>&1
bash bench6.sh compare_new wave8single 0 BENCH_C=1,1,1 >compare_new.log 2>&1
```

原始分段探针仅安装在 p8svc，不进入发布服务。服务器 `/workspace/h3-eval/notes-v08-single/` 保存日志、计时器、分项统计和本轮 README。
