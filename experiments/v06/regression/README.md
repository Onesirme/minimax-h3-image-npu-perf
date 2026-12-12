# 功能回归

在项目根目录用 `H3_TEST_4K=1 python -m unittest discover -s tests -v`。Windows 使用项目虚拟环境，Linux 设置 `GLOO_SOCKET_IFNAME=lo`、`OMNI_SOURCE=/vllm-workspace/vllm-omni`。

- Windows 共 31 项，通过 30 项。当前 wheel 缺少 Gloo 传输，跳过 1 项。
- Linux 共 31 项，全部通过，包含双进程 Gloo。
- 新增非整除分块、投影输出形状、异常等待、三层残差及归一化、ControlNet 回退和配置校验。CPU 用例检查控制流及计算顺序，NPU 完整出图另列。

日志在服务器 `/workspace/h3-eval/notes-v06/local.log` 和 `linux6.log`。

[返回对照表](../README.md)
