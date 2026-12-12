# 双请求调度及通信回归

在项目根目录执行，使用对应 PyTorch 环境。Windows 的 OMNI_SOURCE 指向同级 vllm-omni，Linux 指向镜像的 /vllm-workspace/vllm-omni，版本均为 eb8b991。

```bash
GLOO_SOCKET_IFNAME=lo H3_TEST_4K=1 OMNI_SOURCE=/vllm-workspace/vllm-omni python3 -m unittest discover -s tests -v
```

1. Windows 首轮 新增启动选项测试时将原用例的 mock 断言放错方法，出现 NameError。恢复原断言位置。
2. Windows 复跑 27 项中 26 项通过，Windows 构建缺少 Gloo，双进程测试跳过。
3. Linux 首轮 仅同步了推理文件和 tests，test_http 无法导入 smoke。补齐同版本 smoke.py。
4. Linux 复跑 27 项全部通过，含双进程 Gloo 和 4K 组装校验。

新增测试用合成张量检查两条请求的文本与图像注意力互不混合、右侧填充的位置编码、单请求分派、异步归约等待和异常清理。真实 NPU 出图与 HCCL 测试另行记录，单元测试不判断图文质量。
