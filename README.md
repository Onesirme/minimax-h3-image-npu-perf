---
hardware: NPU
tags:
  - NPU
---

# MiniMax-H3-Image 昇腾 A3 文生图推理优化

[昇腾平台模型适配调优挑战赛 · 文本生成图片专题](https://competitions.atomgit.com/competition/2128344276733841409/publish)

**实验分支 `perf/a3-dense`** 以一张 A3、两个逻辑 die、各 64 GiB HBM 为目标。各进程独立分配显存。主机内存和设备峰值尚未在评测机测得。

本分支参考 Ascend/model-agent 公开竞赛 PR 的调度思路。以下 PR 在本地快照中均为开放状态，代码库根许可为 BSD-3-Clause。这里独立实现文生图逻辑，未复制 PR 源码或使用其成绩。

| 参考 | 快照提交 | 在本项目中的应用 |
| --- | --- | --- |
| [ddplys #8588](https://gitcode.com/Ascend/model-agent/merge_requests/8588) | `dc26cac8b60321569d611cd6d9255f7aa56d491d` | 等到下一组本地 VAE 解码结束再等待上一组通信 |
| [weixin_48871913 #8659](https://gitcode.com/Ascend/model-agent/merge_requests/8659) | `05acbb52bc3465d8b9dcf72379336d0472181372` | 直接写入发送区，用接收缓冲区视图还原顺序，避免合并后再整块拷贝 |
| [Bug_Factory_w #9057](https://gitcode.com/Ascend/model-agent/merge_requests/9057) | `174cdc456c65a3cd44a6c6d936ffb6dc960f27b6` | 只清零双 die 分配不齐时的空槽，保留有效块的完整写入 |

服务使用 vLLM-Omni 和评测机挂载的官方权重。双设备时，DiT 全程驻留 NPU，文本编码器按层分配到主机和 NPU。VAE 将同一张图片的同形分块合批解码，再按行合并相同宽度的接缝计算。仓库不含模型权重、预生成图片或预编译产物。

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
2. **文本编码器分层放置**。在 TP2 下，插件在原生解码层构造时将前 10 层分片直接分配到 CPU。沿用上游权重加载器完成切分、融合参数装载与完整性检查。首次放置时包装这些层，每次调用只将当前层参数和缓冲区原样送往计算设备，通过 `torch.func.functional_call` 运行原层。其余层保留在 NPU。主机层只参与文本编码，六次 DiT 前向无需反复搬运这些层。未增加每请求从磁盘重读权重的路径。
3. **VAE 接缝合并**。每块的位置与重叠区沿用官方网格。对同一行纵向接缝统一调用原生 `_blend`，再按相邻水平重叠宽度分组。水平左操作数始终取原始左块，保留四块交点的计算顺序。分块形状不齐或列数不足时回退到原生拼图。接缝合并保留分辨率、裁剪区和插值系数。
4. **数值约束**。沿用镜像的 DiT 和 Qwen3-VL BF16 路径、原有 FP32 累加和 PDD 输出头，以及官方 VAE 解码的 BF16 自动混合精度和 FP32 RoPE 频率。不量化、不剪枝、不跳步，不复用请求特征，不对提示词或种子做特判。启用 Laser Attention 时使用镜像内置的输入缩放与 FP16 中间计算，浮点结果可能改变。保留框架自身与输入提示词无关的时间步投影优化。

### A3 稠密计算实验

以下选项只在 TP2 默认开启。各 rank 使用同一份环境配置。

- `H3_NZ=1` 在首次去噪前将每个 DiT 块的 QKV、注意力输出和两个 MLP 投影权重转为 FRACTAL_NZ 布局。只改变 BF16 存储排列，沿用原生投影和通信。设为 0 保留镜像布局。
- `H3_HOST_LAYERS=10` 减少每次文本编码时的主机传输。每个 rank 的十层打包参数约 4.54 GiB。`H3_PIN=1` 优先将其分配在锁页内存，随后在计算流上发起非阻塞拷贝，原始 CPU 参数保持存活。锁页分配失败时使用普通主机内存。显存紧张时可将主机层数调回 20。
- `H3_LASER=1` 在未指定 `MINDIE_SD_FA_TYPE` 时选择镜像支持的 `ascend_laser_attention`。使用完整稠密注意力。上游将 Q、K、V 按 256 缩放以避免 FP16 中间值溢出，并相应调整注意力系数及输出。该路径和默认变长注意力存在数值差异。对照实验请先取消外部的 `MINDIE_SD_FA_TYPE`，再设 `H3_LASER=0`。

还原上一版双 die 配置可执行

```bash
env -u MINDIE_SD_FA_TYPE H3_HOST_LAYERS=20 H3_LASER=0 H3_NZ=0 H3_PIN=0 \
  bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
```

### 双 die 基础优化

- **文本编码器**。上游加载器完成参数检查和 TP 切分后，按层将同类型、连续的 CPU 参数打包。各参数起始偏移按 512 字节对齐，保留参数对象和原精度。打包后的每层只发起一次主机到设备传输，以视图恢复各参数。逐层替换存储，打包时多占一层的临时主机空间。含缓冲区、混合类型或非连续布局的层沿用逐张量传输。
- **VAE 解码**。每个 die 在一次汇集范围内，将同形状、同精度、同设备的单图分块沿 batch 维拼接，调用原生解码器，再沿 batch 维拆回原顺序。每块仍有独立的注意力序列与位置编码。异形输入保留逐块处理，尾批按实际块数解码。默认 `H3_TILE_BATCH=8`，范围 1 至 32，实际批量不超过 `H3_TILE_CHUNK`。设为 1 可恢复逐块解码。批量变化可能改变算子选择和舍入，需要用相同请求实测。
- **VAE 汇集**。逻辑设备 0 和 1 分别解码偶数块和奇数块，各自按原生顺序分批解码。默认每个 die 累积 32 块后运行异步 AllGather，最多保留一个未等待的通信任务。下一组的解码可与上一组的传输重叠。按 441 块算，每个 die 的完整发送区从 221 个槽降至每组最多 32 个槽，轮次从 1 增至 7。两组发送区可短暂共存，接收结果仍保留全部有效块。没有减少总传输数据量，实际收益取决于 HCCL 开销。
- **对照**。设置 `H3_PACK=0` 关闭打包，设置 `H3_TILE_CHUNK=0` 恢复原生 VAE 汇集。如需对照主分支，先还原上述上一版配置，再同时关闭打包和分组汇集。非零块数取 1 至 256，两个 rank 必须相同。只有双设备、eager 解码且未启用梯度时走分组逻辑。

| 逻辑设备数 | 执行策略 | 注意事项 |
| --- | --- | --- |
| 1 | 原生 DiT 与文本编码器逐层卸载 | 需要约 124 GiB 主机权重空间及额外运行内存，低内存单设备无法保证启动 |
| 2 | DiT TP2、文本编码器 TP2，前 10 层由主机供给 | 双 64 GiB 开发机已实测，采样值见下文 |
| 4 / 8 | 仅在资源允许且显式指定时采用 TP4 / TP8 | 权重常驻，使用原生并行 VAE 分块 |

默认最多使用两个可见逻辑设备。`H3_DEVICES` 或 `--devices` 可指定 1、2、4、8，但不能超过可见数量。`H3_HOST_LAYERS` 仅在 TP2 时允许设置为 0 至 50，调大可降低 NPU 权重占用，同时增加主机内存与传输量。0 关闭分层。`H3_ROWS=0` 恢复官方拼图，可在同一设备布局下单独对照。`PYTORCH_NPU_ALLOC_CONF` 默认 `expandable_segments:True`，保留外部设定。插件仅作用于本次服务进程及子进程。

## 验证记录

### 新分支开发机自测

在下文的同一台开发机使用相同的 AI Perf 0.14.0 顺序请求方式。两组都保留 6 步和 4096×4096 单张 PNG。首次去噪的权重布局整理发生在框架自带预热期，未在启动阶段加入样例或提示词。

| 配置 | zh4k-001 | zh4k-002 | 平均 | 成功 |
| --- | ---: | ---: | ---: | ---: |
| 默认 Laser、NZ、10 层主机参数 | 16.028 s | 15.986 s | 16.007 s | 2/2 |
| 仅关闭 Laser（`H3_LASER=0`） | 18.339 s | 18.222 s | 18.280 s | 2/2 |

关闭 Laser 且未外设 `MINDIE_SD_FA_TYPE` 时，两张样例的 RGB 像素均与 42fdf4a 完全一致。相对 main 的平均绝对差分别为 0.173 和 0.143。

默认配置比 42fdf4a 的一次双样例均值降低约 28.0%。两个 die 的最高采样占用为 61,125 和 60,831 MiB，容器 RSS 最高采样值为 19,902 MiB。默认配置的 8 位 RGB 通道相对 main 的平均绝对差为 7.369 和 4.944，最大差 255。像素差不能代替官方 CLIPScore。隐藏题库性能和质量仍待平台验证。

### 上一版双 die 开发机对照（42fdf4a）

两版先在同一台 A3 依次运行两个别名请求和一个未知模型名的拒绝测试，然后用独立环境中的 AI Perf 0.14.0 顺序发送两条公开样例。并发 1，端点 `/v1/images/generations`，单图 4096×4096，6 步，CPU 随机数生成器。下表使用 AI Perf 请求延迟，不计启动和前面的接口检查。

| 版本 | zh4k-001 | zh4k-002 | 平均 | 成功 |
| --- | ---: | ---: | ---: | ---: |
| main 4ddee1b | 24.986 s | 25.183 s | 25.085 s | 2/2 |
| 42fdf4a，合批 8 | 19.765 s | 24.688 s | 22.226 s | 2/2 |

两条样例均值降低 11.4%。分支同时开启文本权重打包、异步汇集及分块合批，无法由此确定单项收益。两个版本分别约 130 s 和 128 s 就绪。分支运行时按约 2 秒间隔采样，两个 die 的最高观测 HBM 占用为 55,548 和 55,257 MiB，容器 RSS 最高观测值为 43,700 MiB。停止测试时向进程组发送 SIGTERM 后，worker 通信记录了 EOFError，服务退出码为 0。

两版均按实际请求核对提示词和生成参数。每个回复包含一张可完整解码的 PNG。相对于主分支，两个样例的 8 位 RGB 通道平均绝对差分别为 0.1731、0.1434，最大绝对差为 6、9。分支输出有像素差异，尚未用官方 CLIPScore 判定质量。以上为公开样例开发机自测，不代表平台成绩。

### 主分支接口验证（4ddee1b）

2026-12-12 在 A3 双 64 GiB、主机配额 128 GiB、CANN 9.2.1、vLLM 0.33.0、vLLM-Omni `eb8b991f` 上完成 TP2 服务自测。权重路径为 `/workspace/model_weights/MiniMax-H3-Image`。使用赛题发布页两条公开样例，按原始参数顺序请求。

| 请求模型名称 | 样例 | HTTP | 图片 |
| --- | --- | --- | --- |
| `MiniMax-H3-Image` | zh4k-001 | 200 | 单张 4096×4096 PNG |
| `/home/model_weights/MiniMax-H3-Image` | zh4k-002 | 200 | 单张 4096×4096 PNG |

主分支两次别名请求的 RGB 像素 SHA-256 都与原版主路径的对应结果一致。另用当前挂载路径完成两次直接请求，输出与对应别名请求逐字节一致。无关模型名仍返回 400。13 项回归测试通过。首轮 AI Perf 客户端因权重目录移动而在加载分词器时中断，上表记录独立 HTTP 自测。官方精度脚本的失败日志没有响应正文，需由平台复评确认。

### CPU 回归与分块对照

本地在 Python 3.12、PyTorch 2.8 CPU 上以固定随机种子构造分块，对照参考镜像对应的 [image_vae.py](https://github.com/vllm-project/vllm-omni/blob/eb8b991ff692c3c304472044ef18772c65bc7eee/vllm_omni/diffusion/models/minimax_h3/image_vae.py)。4K 用例使用 256 像素块和最小 64 像素重叠，网格为 21 × 21。

| 4096 × 4096 三通道拼图 | 对照元素数 | 不一致元素 | 原生 / 优化后 _blend 调用次数 |
| --- | ---: | ---: | ---: |
| BF16 | 50,331,648 | 0 | 840 / 41 |
| FP32 | 50,331,648 | 0 | 840 / 41 |

Linux CPU 回归共 21 项通过。双进程 Gloo 测试将 441 个合成 BF16 像素块分别送入官方汇集及拼图路径、分组异步汇集及按行拼图路径。两个进程各自得到的 50,331,648 个数值均与对应参考结果一致。另以小型模块检查 FP16、BF16、FP32 参数打包、地址偏移、前向输出和参数恢复。这些 CPU 测试未执行模型推理，不能据此推断 HCCL 耗时、显存峰值、CLIPScore 或端到端加速比。

| 官方指标 | 条件 | 当前状态 |
| --- | --- | --- |
| CLIPScore | 同批样本对照，门槛 ≥ 0.375 | 未实测，尚无法判定达标 |
| AI Perf 端到端耗时 | 官方脚本、aiperf 0.14.0、平台题库 | 待复评 |

### 复现

```bash
# 不加载权重，打印双设备启动参数
bash start.sh --dry-run --devices 2

# 本地回归，OMNI_SOURCE 指向上面链接对应提交的源码根目录
GLOO_SOCKET_IFNAME=lo H3_TEST_4K=1 OMNI_SOURCE=../vllm-omni python3 -m unittest discover -s tests -v

# 仅用于人工联调，服务就绪后在另一终端运行
python3 smoke.py '雨后的江边，一辆自行车停在暖色路灯下' --seed 42
# 通过短名称检查相同权重
python3 smoke.py '雨后的江边，一辆自行车停在暖色路灯下' --seed 42 --model MiniMax-H3-Image --output runs/alias.png
```

本地测试使用 torch、Pillow、uvicorn。缺少上游源码时会跳过源码契约、拼图和双进程对照。双进程测试需要可用的 Gloo 传输层。`H3_TEST_4K=1` 为测试额外启用完整尺寸的合成像素对照，不参与服务启动。人工联调脚本会检查返回数量、PNG 完整性和尺寸，并把图片保存到 `runs/sample.png`。正式评测请另用官方 AI Perf 和 CLIPScore 脚本，保留同一提交的原始结果。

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
