# v0.8 · 减少单图权重传输

本页保留原始 101ac58 的测量。后续改动见 [单图热点与计算流水线](single/README.md) 和 [AdaLN 预计算与四个小投影副本](placement/README.md)。

2026-12-13 · A3 双 die TP2 · 每组服务预热一次，AIPerf 0.14.0 并发 1，两条公开 4096×4096 提示词连续跑两轮。表中每个轮次都链接到具体方法、逐图延迟和像素摘要。主机权重列只计主动放在 CPU 的指定模块，按每个 rank 计算，不含其他主机内存和文件缓存。

| 版本 | 文本卸载层数 | 主机权重 GiB | 第一轮 s | 第二轮 s | 客户端均值 s | 引擎均值 s | 峰值 HBM GiB/Die |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.7 | 10 | 4.540 | [14.769](fast7/run1-c1/README.md) | [14.832](fast7/run2-c1/README.md) | 14.800 | 14.643 | 59.40 |
| v0.7 | 3 | 1.360 | [14.883](slim8/run1-c1/README.md) | [14.800](slim8/run2-c1/README.md) | 14.841 | 14.582 | 62.56 |
| v0.8 | 0 | 1.101 | [14.901](zero8/run1-c1/README.md) | [14.751](zero8/run2-c1/README.md) | 14.826 | 14.485 | 62.83 |
| v0.7 复测 | 10 | 4.540 | [14.983](repeat8/run1-c1/README.md) | [15.022](repeat8/run2-c1/README.md) | 15.002 | 14.627 | 59.40 |

v0.7 初测来自 [前一轮实验](fast7/run1-c1/README.md)，后续按 3 层、0 层、10 层依次复测。紧接 v0.8 运行的 v0.7 复测均值为 15.002 秒，v0.8 为 14.826 秒。客户端延迟相对复测变化 -1.17%，引擎变化 -0.97%。每组只有四次单图计时，系统和客户端负载会影响结果，未确认稳定的端到端提速。v0.8 保留在独立分支。

## 单图布局

v0.8 将每个 rank 原来 4.54 GiB 的十层主机文本权重变为零。输入视觉塔的块和合并层共 1.101 GiB 留在主机，纯文生图无需传输这些权重。其余组件使用与 v0.7 相同的精度。显存最高采样为 62.83 GiB，距离 64 GiB 约 1.17 GiB。采样间隔约两秒，可能错过瞬时峰值。更多输入长度与显存占用仍待验证。合批模式保持十层文本卸载。

[旋转编码微测](rope/README.md) · [功能回归与数值检查](checks/README.md)

## 复测

在空闲测试机依次运行。服务目录 wave7 是 main 上的 v0.7，wave8 是实验分支。使用新的输出目录名。客户端与 [v0.7 初测](fast7/run1-c1/README.md) 相同。使用每条请求的结束减开始时间求均值，并与 AIPerf CSV 交叉核验。引擎时间来自 OmniTiming 日志，不含预热。服务器的完整命令、原始输出和采样在 `/workspace/h3-eval/`，精简记录和每项 README 在 `/workspace/h3-eval/notes-v08/`。

```bash
cd /workspace/h3-eval
bash bench6.sh rerun3 wave7 3 BENCH_C=1,1 >rerun3.log 2>&1
bash bench6.sh rerun0 wave8 0 BENCH_C=1,1 >rerun0.log 2>&1
bash bench6.sh rerun10 wave7 10 BENCH_C=1,1 >rerun10.log 2>&1
```
