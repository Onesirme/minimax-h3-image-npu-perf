# v0.8 功能与精度检查

- Windows 虚拟环境运行 `H3_TEST_4K=1 python -m unittest discover -s tests -v`。35 项通过 34 项，跳过当前 wheel 缺少的 Gloo。Linux 服务器设置 `GLOO_SOCKET_IFNAME=lo` 及 `OMNI_SOURCE=/vllm-workspace/vllm-omni`，35 项全部通过。
- 新测试用模拟模块确认所有文本层保留、设备检查所依赖的首个参数仍在目标设备、视觉塔调用按需装入、调用结束后参数恢复。真实 A3 上仅测了文生图，未测图像输入。
- 使用当前分支运行 `python3 experiments/v07/boundaries.py`。总行数 16384、16400、16512、16528、16656，分别检查原生与优化的投影、Q 和 K 的旋转、Laser Attention。20 项逐元素一致。
- 3 层与 0 层两种方案，分别将两轮 4 张结果和 v0.7 初测对应样例解码为 8 位 RGB，逐像素比较。8 次对比的最大通道差和不同像素数均为 0。不据此推断未见样例的 CLIPScore。

服务器记录保存在 `/workspace/h3-eval/notes-v08/` 下的 `placement.log`、`linux8.log`、`edges8.log` 和各组 `difference.jsonl`。

[返回对照](../README.md)
