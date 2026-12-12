# v0.5 双缓冲回归

在 v0.4 测试 基础上补充 3 个 CPU 测试，模拟计算流和拷贝流，验证 10 层只复用 2 个缓冲区、每层读到正确权重、覆盖前设置等待、异常后清空请求上下文和非锁页内存回退。启动测试同时验证 H3_PREFETCH 参数范围。模拟测试不测真实传输速度。

```bash
GLOO_SOCKET_IFNAME=lo H3_TEST_4K=1 OMNI_SOURCE=/vllm-workspace/vllm-omni python3 -m unittest discover -s tests -v
```

- Windows 环境 30 项中 29 项通过，因没有 Gloo 跳过 1 项。
- Linux 开发机 全部 30 项通过，含双进程 Gloo。
