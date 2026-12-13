# 回归与形状边界

在项目根目录运行 `H3_TEST_4K=1 python -m unittest discover -s tests -v`。Linux 另设 `GLOO_SOCKET_IFNAME=lo` 与 `OMNI_SOURCE=/vllm-workspace/vllm-omni`。Windows 共 38 项，37 项通过，缺少 Gloo 的 1 项跳过。Linux 共 38 项，全部通过。新增测试覆盖不等长末块、跨流依赖、异常等待、禁用条件和原生回退。

空闲 A3 上运行 [check_shapes.py](../check_shapes.py)，使用种子 208，长度 16384、16400、16512、16528、16656、16896。每组分别比较旋转后的 Q、K、原始 V、原始 Q、K、残差、调制结果，共 42 个张量，全部与原始 v0.8 调度逐元素一致。另以两条公开 4K 样例运行三轮，对 101ac58 的同题输出逐像素检查，六张图的变化像素数均为零。

日志位于服务器 `/workspace/h3-eval/notes-v08-single/` 下的 `local.log`、`linuxsingle8.log`、`shapes8.log` 和每轮 `difference.jsonl`。

[返回汇总](../README.md)
