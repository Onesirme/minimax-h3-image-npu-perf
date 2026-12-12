# 运行与回归记录

Windows 执行 `H3_TEST_4K=1 python -m unittest discover -s tests -v`，首次 34 项中有 2 项出错，模拟张量只接受 `stride()`，未实现 `stride(1)`。修正模拟接口后 33 项通过，当前 Windows wheel 缺少 Gloo，跳过 1 项。服务器 Linux 用相同命令并设置 `GLOO_SOCKET_IFNAME=lo` 和 `OMNI_SOURCE=/vllm-workspace/vllm-omni`，34 项全部通过。

回归覆盖请求有效前缀、非目标形状与设备回退、启动开关、跨层残差、CPU 双缓冲及 TP2 汇集。首次和复测日志见服务器 `/workspace/h3-eval/notes-v07/initial.log`、`second.log`、`linux7.log`。

[返回汇总](../README.md)
