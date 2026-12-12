---
hardware: NPU
tags:
  - NPU
---

# MiniMax-H3-Image 昇腾 A3 文生图推理优化

[昇腾平台模型适配调优挑战赛 · 文本生成图片专题](https://competitions.atomgit.com/competition/2128344276733841409/publish)

服务使用 vLLM-Omni 和评测机挂载的官方权重。双设备时，DiT 全程驻留 NPU，文本编码器按层分配到主机和 NPU。VAE 逐块解码，再按行合并相同宽度的接缝计算。仓库不含模型权重、预生成图片或预编译产物。

## 启动

在赛事参考镜像 `quay.io/ascend/vllm-omni:minimax-h3-image-a3` 中执行以下命令。

```bash
bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
```

- 直接以前台进程启动。使用镜像内的 Python、torch_npu、vLLM 和 vLLM-Omni，不执行 pip 安装。模型目录须包含官方 `model_index.json`、DiT、VAE、PDD、分词器及处理器文件。文本编码器优先使用 `text_encoder/`，否则由原生加载器从本机缓存查找官方依赖。
- 默认 HTTP 端口为 `8000`。未指定端口和自定义主机时，同一服务也尝试监听本机 `127.0.0.1:18089`，供昇腾部署示例使用。显式 `--port` 优先于 `PORT`，二者任一设置时仅使用指定端口。
- 查询 `GET /v1/models`，使用首个返回的模型 ID（默认是传入的权重绝对路径）。向 `POST /v1/images/generations` 发送标准文生图请求。保留提示词、随机种子、尺寸、6 步采样、引导系数 1、单图、CPU 随机数生成器、无损 PNG 和 b64_json。
- 参考镜像的图片接口只比较首个模型名，其他已公布的名称也可能报 HTTP 400。通过 vLLM 的 `--middleware` 注册 `plugin/h3_alias.py`，仅在文生图接口将同一权重的已登记别名解析为首个名称。支持短名、MiniMaxAI 和 MiniMax 仓库名、两种挂载路径及传入路径。其余请求字段不变，未知模型继续交给框架校验。
- 脚本只启动服务。性能评测和精度评测由外部官方脚本执行，不在启动阶段发出推理请求。

## 实现与精度

1. **加载与内存分配**。启动器依据 PyTorch 可见的逻辑 NPU 数量和调度器掩码选择并行度，不扩大设备可见范围。关闭多线程权重加载，减少分片同时驻留造成的内存峰值。使用 eager 执行和可扩展内存段。实际占用取决于容器配额和权重布局。
2. **文本编码器分层放置**。在 TP2 下，插件在原生解码层构造时将前 20 层分片直接分配到 CPU。沿用上游权重加载器完成切分、融合参数装载与完整性检查。首次放置时包装这些层，每次调用只将当前层参数和缓冲区原样送往计算设备，通过 `torch.func.functional_call` 运行原层。其余层保留在 NPU。主机层只参与文本编码，六次 DiT 前向无需反复搬运这些层。未增加每请求从磁盘重读权重的路径。
3. **VAE 接缝合并**。每块仍按官方网格单独解码。对同一行纵向接缝统一调用原生 `_blend`，再按相邻水平重叠宽度分组。水平左操作数始终取原始左块，保留四块交点的计算顺序。分块形状不齐或列数不足时回退到原生拼图。该优化不改变解码器批量、分辨率、裁剪区或插值系数。
4. **数值约束**。沿用镜像的 DiT 和 Qwen3-VL BF16 路径、原有 FP32 累加和 PDD 输出头，以及官方 VAE 解码的 BF16 自动混合精度和 FP32 RoPE 频率。没有新增 dtype 转换、量化、剪枝、近似注意力、跳步、跨请求特征复用或请求特判。保留框架自身与输入提示词无关的时间步投影优化。

| 可见逻辑设备 | 默认策略 | 注意事项 |
| --- | --- | --- |
| 1 | 原生 DiT 与文本编码器逐层卸载 | 需要约 124 GiB 主机权重空间及额外运行内存，低内存单设备无法保证启动 |
| 2 | DiT TP2、文本编码器 TP2，前 20 层由主机供给 | 设计目标为双 64 GiB 设备，实际峰值未测 |
| 4 / 8 | DiT 和文本编码器分别采用 TP4 / TP8 | 权重常驻，使用原生并行 VAE 分块 |

`H3_DEVICES` 或 `--devices` 可限制为 1、2、4、8，默认选择不超过可见数量的最大支持值。`H3_HOST_LAYERS` 仅在 TP2 时允许设置为 0 至 50，调大可降低 NPU 权重占用，同时增加主机内存与传输量。0 关闭分层。`H3_ROWS=0` 恢复官方拼图，可在同一设备布局下单独对照。`PYTORCH_NPU_ALLOC_CONF` 默认 `expandable_segments:True`，保留外部设定。插件仅作用于本次服务进程及子进程。

## 验证记录

2026-12-12 在 A3 双 64 GiB、主机配额 128 GiB、CANN 9.2.1、vLLM 0.33.0、vLLM-Omni `eb8b991f` 上完成 TP2 服务自测。权重路径为 `/workspace/model_weights/MiniMax-H3-Image`。使用赛题发布页两条公开样例，按原始参数顺序请求。

| 请求模型名称 | 样例 | HTTP | 图片 |
| --- | --- | --- | --- |
| `MiniMax-H3-Image` | zh4k-001 | 200 | 单张 4096×4096 PNG |
| `/home/model_weights/MiniMax-H3-Image` | zh4k-002 | 200 | 单张 4096×4096 PNG |

两次别名请求的 RGB 像素 SHA-256 都与原版主路径的对应结果一致。另用当前挂载路径完成两次直接请求，输出与对应别名请求逐字节一致。无关模型名仍返回 400。13 项回归测试通过。首轮 AI Perf 客户端因权重目录移动而在加载分词器时中断，上表记录独立 HTTP 自测。官方精度脚本的失败日志没有响应正文，需由平台复评确认。

本地在 Python 3.12、PyTorch 2.8 CPU 上以固定随机种子构造分块，对照参考镜像对应的 [image_vae.py](https://github.com/vllm-project/vllm-omni/blob/eb8b991ff692c3c304472044ef18772c65bc7eee/vllm_omni/diffusion/models/minimax_h3/image_vae.py)。4K 用例使用 256 像素块和最小 64 像素重叠，网格为 21 × 21。

| 4096 × 4096 三通道拼图 | 对照元素数 | 不一致元素 | 原生 / 优化后 _blend 调用次数 |
| --- | ---: | ---: | ---: |
| BF16 | 50,331,648 | 0 | 840 / 41 |
| FP32 | 50,331,648 | 0 | 840 / 41 |

这些数据只衡量 CPU 上的拼图一致性和函数调用次数。另以小型 BF16 模块检查分层包装前后的输出和参数恢复。开发机自测未覆盖官方隐藏题库和精度评分。

| 官方指标 | 条件 | 当前状态 |
| --- | --- | --- |
| CLIPScore | 同批样本对照，门槛 ≥ 0.375 | 未实测，尚无法判定达标 |
| AI Perf 端到端耗时 | 官方脚本、aiperf 0.14.0、平台题库 | 待复评 |

### 复现

```bash
# 不加载权重，打印双设备启动参数
bash start.sh --dry-run --devices 2

# 本地回归，OMNI_SOURCE 指向上面链接对应提交的源码根目录
OMNI_SOURCE=../vllm-omni python3 -m unittest discover -s tests -v

# 仅用于人工联调，服务就绪后在另一终端运行
python3 smoke.py '雨后的江边，一辆自行车停在暖色路灯下' --seed 42
# 通过短名称检查相同权重
python3 smoke.py '雨后的江边，一辆自行车停在暖色路灯下' --seed 42 --model MiniMax-H3-Image --output runs/alias.png
```

本地测试使用 torch、Pillow、uvicorn。缺少上游源码时会跳过源码契约和拼图对照两项。人工联调脚本会检查返回数量、PNG 完整性和尺寸，并把图片保存到 `runs/sample.png`。正式评测请另用官方 AI Perf 和 CLIPScore 脚本，保留同一提交的原始结果。

## 交付清单

| 文件 | 说明 |
| --- | --- |
| `start.sh`、`launch.py`、`serve.py` | 评测入口、并行参数、原生 HTTP 服务启动 |
| `plugin/` | 推理优化和离线插件注册信息，须保留完整目录 |
| `README.md` | 方案、复现方法、局部数值对照，待补官方精度 |
| `tests/`、`smoke.py` | CPU 回归和可选单请求检查 |

可选的 `benchmark.output`、Model Agent 调优截图、社区贡献 PR 报告本版未附。

## 技术参考

- [Ascend-SACT 的 MiniMax-H3-Image-NPU 文生图调用示例](https://ai.gitcode.com/Ascend-SACT/MiniMax-H3-Image-NPU) 使用权重路径作为模型名。这里使用评测镜像已有的实现，未套用其针对另一版本的补丁。

- [vLLM-Omni 初始模型支持](https://github.com/vllm-project/vllm-omni/pull/10120) 和 [昇腾部署配置](https://github.com/vllm-project/vllm-omni/blob/486ea32b732b278f2d1e0784021185932c34f2e3/recipes/MiniMaxAI/MiniMax-H3-Image-NPU.md) 提供了原生 pipeline、TP 和逐层卸载配置。
- [MindIE-SD 的 H3-Image 昇腾指南](https://github.com/Ascend/MindIE-SD/blob/dev/examples/minimax-h3-image/infer.md) 提供了权重布局和 A3 环境参考。
- [同赛题公开部署记录](https://gitcode.com/be_pinnacle1/minimax-h3-image-vllmomini) 提示了低内存下的权重加载风险。本实现只分层放置部分文本编码器参数，独立实现拼图优化，未采用其他项目的评测结果。
