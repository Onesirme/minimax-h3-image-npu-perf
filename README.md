---
license: apache-2.0
hardware: NPU
tags:
  - NPU
---

# MiniMax-H3-Image 昇腾 A3 文生图推理优化

> [昇腾平台模型适配调优挑战赛 · 文本生成图片专题](https://competitions.atomgit.com/competition/2128344276733841409/publish) ｜ 镜像仓库：[AtomGit](https://atomgit.com/A_Yang666/minimax-h3-image-npu-perf) · [GitHub](https://github.com/Onesirme/minimax-h3-image-npu-perf)

## 项目介绍与最终成绩

本项目面向**单张华为昇腾 Atlas 800T A3（双逻辑 die，TP2）**，针对 4K（`4096×4096`）文生图模型 **MiniMax-H3-Image** 进行全栈推理优化，在**严格零量化（纯 BF16/FP16 输入 + FP32 累加）、完整 6 步去噪、50 层 DiT 全量稠密注意力、无损 PNG 输出**的合规约束下，最终在赛事官方评测取得 **`65.944 分`**（对应提交 `355606b` / `R59-s1`）：

- **最终官方成绩**：**`65.944 分`**（按赛事官方评分公式 `Score = 100 - T_15 / 6` 折算，15 张 `4096×4096` 无损 PNG 正式评测总耗时约 **`204.34 s`**、单图约 **`13.62 s`**、吞吐约 **`4.40 张/分钟`**）；较早期双 die 版本 `v0.7`（`339.19 s` / `43.468 分`）提速 **`1.66×`**，总分提升 **`+22.476 分`**。
- **质量与零误差保证**：官方 `R57-final`（`318958c`）10 题平均 **`CLIPScore = 0.389882`**（达标门槛 `≥ 0.375`）、请求错误 `0`；最终提交 `R59-s1` 在其基础上仅叠加 4 项 `0-bit` 优化，开发机 16/16 张 4K RGB 像素与 `R57-final` **逐位一致（`PSNR = inf`）**。
- **开发机端到端实测（24 AIC / 48 AIV，并发 5）**：15 张不同 4K 图像正式总耗时 **`161.743 s`**（8 核，平均 **`10.783 s/图`**）/ **`164.924 s`**（1 核，平均 **`10.995 s/图`**）；1/8/16 核独立空缓存 5/5 扩展冷编译全通过，423/423 单元测试全通过。

### 官方评测演进记录

| 阶段 / 版本 | 官方 15 张 4K 耗时 | 平均吞吐（单图耗时） | 官方 CLIPScore | 官方得分 | 核心优化里程碑 |
| --- | ---: | ---: | ---: | ---: | --- |
| `v0.7`（早期双 die） | `339.19 s` | `2.653 张/分`（`22.61 s`） | `0.394643` | `43.468` | 双 die TP2 + FRACTAL_NZ + Laser IO + Triton RoPE |
| `v1.1`（`e7ca818`） | `280.59 s` | `3.207 张/分`（`18.71 s`） | `0.394643` | `53.235` | 请求级合批 + DiT 块链融合 + 计算通信重叠 |
| `v1.1+` | `278.12 s` | `3.236 张/分`（`18.54 s`） | `0.394643` | `53.647` | 双 die 调度与分块重叠进一步调优 |
| `R39b / R40` | `213.84 s` | `4.208 张/分`（`14.26 s`） | `0.393734` | `64.360` | 自研 AscendC/CATLASS 算子 + Peer-HBM SIO + M12 FA + VAE 32 块图捕获 + 4K 极速后处理 |
| `R44b`（`643cae9`） | `208.58 s` | `4.314 张/分`（`13.91 s`） | `0.389787` | `65.237` | 纯 BF16 Strassen-Winograd QKV/FC1 + Qwen3-VL 共享池全零预捕获 NPUGraph |
| `R57-final`（`318958c`） | `206.95 s` | `4.348 张/分`（`13.80 s`） | `0.389882` | `65.509` | M36g/h 多文档 FA + 全链路 AscendC VAE + 精确 HWC RGB 拼图 + 20/40 AIV 自适应 PeerHBM |
| **`R59-s1`（`355606b`，最终版）** | **约 `204.34 s`**\* | **约 `4.40 张/分`（`13.62 s`）**\* | **与 `R57-final` 16/16 逐位一致** | **`65.944`** | **M12 `EB_512` UnitFlag + R57f FC1 零排水预载 + R58b2 B3 PeerHBM + M57a 4 MiB 流式 Base64 JSON** |

> \*注：赛事最终榜单成绩为 **`65.944 分`**（对应赛前最终提交 `355606b` / `R59-s1`）。表中 `R59-s1` 的 `≈ 204.34 s` / `13.62 s/图` 按赛事官方评分公式 `Score = 100 - T_15 / 6` 折算（前 6 轮官方日志均与该公式精确吻合，误差 `0.000000`）；开发机 16/16 张 4K 输出与 `R57-final`（官方 `CLIPScore = 0.389882`）逐位一致（`PSNR = inf`）。

## 核心功能与架构

项目通过 vLLM 插件机制零侵入挂载（`plugin/`），涵盖 **5 个自动冷编译的 AscendC/CATLASS NPU 扩展**与 **1 个主机 C/流式后处理管线**：

1. **纯 BF16 Strassen-Winograd 稠密投影与零排水预载**（`plugin/m9_fc1.cpp`、`plugin/r24_qkv.cpp`、`plugin/preload_next_layout.hpp`）：针对 DiT 50 层 QKV 与 FC1+SwiGLU 实现一阶纯 BF16 + FP32 累加 Strassen-Winograd GEMM，权重象限重排可逐位（0 ULP）还原；引入四槽工作区、逐图原生尾行边界裁剪以及跨乘积/跨 tile/跨 band 下一块 `A` 布局预载，消除排水空泡与尾部权重重读。
2. **多文档稠密 FlashAttention 与硬件流水同步**（`plugin/m12_fa.cpp`、`plugin/qk_matmul_m12.hpp`、`plugin/pv_matmul_m12c.hpp`）：支持 B=2/3 多图单次发射稠密注意力，QK 与 PV 矩阵乘均启用 `ENABLE_UNIT_FLAG` 硬件同步，核内清零填充区并保证请求严格隔离。
3. **跨 die Peer-HBM SIO 归约、AIC-Only 投影与块链融合**（`plugin/ascendc_ops.cpp`、`plugin/tp_overlap.py`、`plugin/block_chain.py`）：OUT/FC2 投影走纯 AIC CATLASS GEMM，按设备可用 AIV（40/48）自适应分块并通过侧流 `Peer-HBM` SIO 归约与计算重叠，融合双端求和、门控残差、FP32 RMSNorm、AdaLN 调制及下层 Strassen 预处理。
4. **全链路 AscendC 4K ViT-VAE 与精确 HWC RGB 拼图融合**（`plugin/vae_fused_gemm.cpp`、`plugin/vae_w1_swiglu.cpp`、`plugin/vae_fa261.cpp`、`plugin/vae_ops.cpp`）：融合 QKV+Norm+RoPE+Pack、H3VaeFA261、W1+SwiGLU（四槽预载）、OUT/W2+残差缩放及 32 块 NPUGraph；`H3VaeStitchRgb` 在 FP32 严格保留先纵后横的 21×21 重叠拼接顺序并直接写出 HWC `uint8` RGB。
5. **全零输入分桶 NPUGraph 与自适应资源编排**（`plugin/text_fusion.py`、`plugin/nfs_prefetch.py`、`launch.py`）：Qwen3-VL 双 die 文本编码器实现 Peer-HBM AllReduce 与全零输入分桶图捕获（B=3 128–512、B=1 128–256）；启动器支持 NFS 滑动窗口预读及按有效 cgroup CPU 配额自适应并行冷构建扩展。
6. **无损 4K 极速后处理与 4 MiB 流式 Base64 JSON 响应**（`plugin/direct_png.py`、`plugin/pack_rgb.c`、`plugin/fast_json.py`、`plugin/shm_ring.py`）：采用 C/NEON RGB 打包、无压缩 Stored-PNG、共享内存环形槽与 4 MiB 分片流式 Base64 JSON 帧组装，避免 67 MiB 级 Base64 字符串解码与整包 JSON 重扫拷贝。

### 目录结构

```text
minimax-h3-image-npu-perf/
├── start.sh                 # 一键启动入口（默认单卡双 die TP2，监听 0.0.0.0:8000）
├── launch.py                # 并行度探测、5 个 NPU 扩展自适应并发冷编译与服务拉起
├── serve.py                 # vLLM-Omni OpenAI 兼容 HTTP 服务入口
├── smoke.py                 # 单图端到端推理与 4096×4096 PNG 完整性自检脚本
├── plugin/                  # 零侵入 vLLM 插件（AscendC/CATLASS 算子、调度融合、后处理）
│   ├── third_party/         # 随仓提供的 CATLASS 与 FA3 头文件（CANN Open Software License v2.0）
│   └── *.cpp / *.hpp / *.py # DiT（R24/M9/M12/M25）、Peer-HBM、VAE、NPUGraph 与流式响应模块
├── tests/                   # 62 个测试文件（共 423 项 CPU/NPU 回归与合约测试）
├── benchmarks_r3/           # 阶段微基准与压测脚本（服务启动不使用）
├── benchmarks_r8/           # 端到端 15 图开发机模拟基准脚本（服务启动不使用）
└── experiments/             # v0.4–v0.8 历史对照实验记录
```

## 安装部署

### 1. 硬件与软件环境

- **硬件要求**：单张华为昇腾 **Atlas 800T A3**（2 个逻辑 NPU die，单 die 64 GiB HBM），建议主机内存 ≥ 128 GiB。
- **基础镜像**：直接使用赛事官方参考镜像 **`quay.io/ascend/vllm-omni:minimax-h3-image-a3`**（已预装 CANN 9.2.1、`bisheng` 编译器、Python 3.12、PyTorch / `torch_npu`、vLLM 与 vLLM-Omni），**无需额外执行 `pip install`**。
- **模型权重**：自行从官方渠道下载 `MiniMax-H3-Image` 权重并挂载至容器内（例如 `/home/model_weights/MiniMax-H3-Image`）；本仓库不含任何模型权重或密钥。

### 2. 获取代码与启动服务

在官方参考容器内拉取仓库并一键启动：

```bash
git clone https://atomgit.com/A_Yang666/minimax-h3-image-npu-perf.git
cd minimax-h3-image-npu-perf

# 启动单卡双 die（TP2）OpenAI 兼容文生图服务，默认监听 0.0.0.0:8000
bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
```

常用启动选项：

```bash
# 仅检查设备探测与启动参数，不加载权重
bash start.sh --dry-run --devices 2

# 指定自定义监听端口或逻辑 NPU 数量（支持 1 / 2 / 4 / 8）
bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image --port 8000 --devices 2
```

> 首次启动时，`launch.py` 会按容器有效 cgroup CPU 配额自动并行冷编译 5 个 AscendC/CATLASS NPU 扩展与主机 C/NEON PNG 库，并加锁原子发布到 `H3_ASCENDC_CACHE` / `H3_PNG_CACHE`；后续重启自动命中缓存。

## 使用说明

### 1. 查询服务状态与模型 ID

```bash
curl -s http://127.0.0.1:8000/v1/models
```

### 2. 调用文生图接口（OpenAI 兼容 API）

```bash
curl -s http://127.0.0.1:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniMax-H3-Image",
    "prompt": "雨后的江边，一辆自行车停在暖色路灯下",
    "size": "4096x4096",
    "n": 1,
    "seed": 42,
    "generator_device": "cpu",
    "num_inference_steps": 6,
    "guidance_scale": 1,
    "response_format": "b64_json",
    "output_format": "png"
  }' | python3 -c "import sys, json, base64; open('output_4k.png', 'wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"
```

### 3. 单图联调脚本与回归测试

```bash
# 服务就绪后，使用自带脚本验证 4096×4096 无损 PNG 生成与解码完整性
python3 smoke.py '雨后的江边，一辆自行车停在暖色路灯下' --seed 42 --output runs/sample.png

# 运行全量单元测试（容器内 423 项）
pytest -q tests/
```

## 开源社区贡献（Upstream PRs）

本项目将具有通用价值的算子、内核、后处理与工程优化整理为 **10 个上游开源 PR**（覆盖 5 个社区仓库）回馈开源社区：

| 开源仓库 | PR / Issue | 贡献内容 |
| --- | --- | --- |
| `vllm-project/vllm-omni` | [PR #12447](https://github.com/vllm-project/vllm-omni/pull/12447) | 4 MiB 分片流式预编码 Base64 图像 JSON 响应（避免 `orjson` 整包重扫拷贝，峰值内存分配降低 15.3×） |
| `vllm-project/vllm-omni` | [PR #12657](https://github.com/vllm-project/vllm-omni/pull/12657) | 为 MiniMax-H3-Image 在昇腾 NPU 上启用设备端 LANCZOS 缩放并缓存卷积核 tap 表 |
| `vllm-project/vllm-omni` | [PR #12788](https://github.com/vllm-project/vllm-omni/pull/12788) | 修复 `encode_image_with_compression` 静默丢弃 PNG 元数据（`iCCP`/`tRNS`）与大写格式名异常 |
| `sgl-project/sglang` | [PR #58791](https://github.com/sgl-project/sglang/pull/58791) | Diffusion 图像接口 4 MiB 流式 Base64 JSON 响应（零拷贝帧组装） |
| `sgl-project/sglang` | [PR #59862](https://github.com/sgl-project/sglang/pull/59862) | 降低无压缩 Stored-PNG 编码路径中的中间内存分配与冗余拷贝 |
| `sgl-project/sglang` | [PR #59866](https://github.com/sgl-project/sglang/pull/59866) | 让 PNG 与 H3 缩放线程池遵循容器 cgroup CPU 配额，避免受限容器 CFS 限流 |
| `cann/catlass` | [PR !2319](https://gitcode.com/cann/catlass/pull/2319) · [Issue #1499](https://gitcode.com/cann/catlass/issues/1499) | `BlockMmad<MmadAtlasA2Preload>` 支持显式 `layoutNextA` / `layoutNextB` 跨任务零排水预载 |
| `Ascend/MindIE-SD` | [PR !1176](https://gitcode.com/Ascend/MindIE-SD/pull/1176) · [Issue #633](https://gitcode.com/Ascend/MindIE-SD/issues/633) | 补充 MiniMax-H3-Image Atlas 800T A3 单卡双 die（TP2）部署与纯 BF16 实测参考 |
| `Ascend/MindIE-SD` | [PR !1209](https://gitcode.com/Ascend/MindIE-SD/pull/1209) | 融合 MiniMax-H3 partial RoPE（96D）与 passthrough（32D）完整 128D Triton 核输出 |
| `Ascend/model-agent` | [PR !10434](https://gitcode.com/Ascend/model-agent/pull/10434) · [Issue #4918](https://gitcode.com/Ascend/model-agent/issues/4918) | 新增 `ascend-dit-a3-pure-bf16-tuning` 昇腾 A3 纯 BF16 DiT 调优方法论 Skill |

### 团队成员

- **GitHub**：[@Onesirme](https://github.com/Onesirme) · [@Ainit-NNTK](https://github.com/Ainit-NNTK) · [@Zenry88](https://github.com/Zenry88) · [@JimmyMa22](https://github.com/JimmyMa22)
- **AtomGit / GitCode**：[@A_Yang666](https://atomgit.com/A_Yang666) · [@gcw_r58esoFa](https://gitcode.com/gcw_r58esoFa) · [@R_ZenRy](https://gitcode.com/R_ZenRy) · [@m0_63005589](https://atomgit.com/m0_63005589)

### 开源许可

本仓库自研代码采用 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) 许可证开源；`plugin/third_party/catlass` 与 `plugin/third_party/fa3` 保留上游版权与 CANN Open Software License Agreement Version 2.0 许可声明。

---

## main (R59-s1) 运行配置、环境变量、算子精度与合规声明

`main (R59-s1)` 面向单张昇腾 A3 的两个逻辑 die。用 `bash start.sh --model-dir /path/to/MiniMax-H3-Image` 启动，默认监听 `0.0.0.0:8000`。下表按未覆盖环境的 TP2 路径列出有效默认值。同行多个值按变量顺序对应，单个值适用于整行。开关用 1 开启、0 关闭。形状、设备或依赖不满足时可回退原算子。

### 启动、构建与资源

| 变量 | TP2 默认值 | 范围与用途 |
|---|---|---|
| `MODEL_PATH`、`PORT` | `/home/model_weights/MiniMax-H3-Image`、8000 | 模型目录、服务端口，命令行优先 |
| `H3_DEVICES` | min(2, 可见数) | 并行度受 `ASCEND_RT_VISIBLE_DEVICES`、`ASCEND_VISIBLE_DEVICES` 限制，继承调度器掩码 |
| `H3_RECIPE_PORT`、`H3_KEEP_ALIVE_SEC` | 1、120 | 默认主机且未指定端口时启用回环 18089，HTTP 保活秒数 |
| `VLLM_WORKER_MULTIPROC_METHOD`、`VLLM_OMNI_TARGET_DEVICE`、`VLLM_TARGET_DEVICE` | spawn、npu、npu | 工作进程及目标设备 |
| `HF_HUB_OFFLINE`、`TRANSFORMERS_OFFLINE`、`PYTHONDONTWRITEBYTECODE` | 1 | 离线加载，禁写字节码 |
| `PYTHONPATH`、`VLLM_PLUGINS` | 前置 plugin、继承 | 若指定插件清单，追加 h3_a3 |
| `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、`NUMEXPR_NUM_THREADS` | 1 | 各 CPU 库的线程上限 |
| `TASK_QUEUE_ENABLE`、`PYTORCH_NPU_ALLOC_CONF` | 1、`expandable_segments:True` | NPU 队列与显存分配 |
| `H3_BUILD_WORKERS` | min(扩展数, 有效 CPU 数)，至少 1 | 手动值限于 1 至扩展数。五个扩展在有效 1/8/16 核下用 1/5/5 个线程，各有 360 秒编译预算 |
| `PYTHON`、`ASCEND_HOME_PATH` | python3、`/usr/local/Ascend/cann-9.2.1` | VAE 子构建沿用 sys.executable，优先工具链的 aarch64-linux/bin/bisheng |
| `H3_PYTHON_ROOT`、`H3_PYTHON_INC` | `/usr/local/python3.12.16`、当前解释器 include | M9/R24 独立构建根目录，启动器提供 M9/R24/M12 头文件目录 |
| `H3_TORCH_DIR`、`H3_TORCH_NPU_DIR` | 当前 torch、torch_npu 包目录 | C++ 队列桥接头文件与链接库 |
| `H3_CATLASS_ROOT`、`H3_FA3_ROOT` | `plugin/third_party/catlass`、`plugin/third_party/fa3` | 本地算子头文件 |
| `H3_ASCENDC_CACHE` | AscendC/VAE 用 `/tmp/h3_ascendc_cache`，其余用系统临时目录 | 扩展构建产物，M9/M12/R24 分子目录，加锁发布 |
| `H3_PNG_CACHE` | `TMPDIR` 或 `/tmp/h3_png_cache` | CPU PNG 库，编译加锁，超时 60 秒 |
| `H3_NFS_PREFETCH`、`H3_NFS_THREADS`、`H3_NFS_WINDOW` | 1、4、可用内存 ≥24 GiB 时 2，否则 1 | 至少两个分片且未指定加载策略时，默认对网络文件系统中超过可用内存 90% 的权重启用预读。`force` 跳过文件系统与容量判断。每个活动 rank 用 1–8 个读线程，窗口为 1–3 个文件 |

### 请求、文本与后处理

| 变量 | TP2 默认值 | 范围与用途 |
|---|---|---|
| `H3_WAVE`、`H3_WAVE_WAIT_MS`、`H3_WAIT_MS` | 3、250、250 | 合并 1–5 个兼容请求，等待 0–500 ms，末项为等待时间的后备值 |
| `H3_FULL_WAIT`、`H3_SMART_WAIT`、`H3_PAIR_WAIT_MS` | 1、1、0 | 启用成组等待、动态结束判定、双请求附加等待毫秒数 |
| `H3_WAVE_NOISE`、`H3_ASYNC_RANDN`、`H3_STAGE_TIME` | 1、1、0 | 按请求种子生成 CPU 噪声并成组广播、异步准备、阶段计时 |
| `H3_HOST_LAYERS`、`H3_VISION_HOST` | 0、1 | 每 rank 主机文本层数 0–50，有主机文本层时视觉模块默认不驻主机 |
| `H3_PACK`、`H3_PIN`、`H3_PREFETCH` | 1 | 主机文本层权重打包、锁页、预取 |
| `H3_PAIR_TEXT`、`H3_CHECK_TEXT` | 1、未设（关） | 合并兼容文本，开启检查时每次对照单条编码，差异超限仅本次回退 |
| `H3_TEXT_FUSION`、`H3_TEXT_ATTN_NZ`、`H3_TEXT_PEER_HBM`、`H3_TEXT_GRAPH` | 1 | Qwen 融合、注意力 NZ 权重、跨 die 归约、图重放。图要求主机文本层为 0、层数为偶数，每层 QKV、O、GateUp、Down 投影无偏置且权重均在 NPU |
| `H3_SHM_RING`、`H3_RGB_SHM` | 1 | IPC 环形槽与 RGB 文件传递。12 个 64 MiB 槽按代次和读者计数保护，空闲空间不足总量 1.5 倍、预分配失败或全忙时回退普通 IPC |
| `H3_DIRECT_PNG`、`H3_STORED_PNG`、`H3_FUSED_PNG` | 1、1、0 | 直接编码 RGB、无压缩 DEFLATE 块、可选融合编码 |
| `H3_FAST_JSON`、`H3_FAST_JSON_CHUNK_BYTES`、`H3_ASYNC_POSTPROC` | 1、4194304、1 | JSON/Base64 拼接、流式 Base64 响应单块上限（默认 4 MiB；非正数或非法值时单块直发整段视图）及异步后处理 |
| `H3_POSTPROC_WORKERS`、`H3_POSTPROC_PACE_MS` | 1/8/16 核为 1/3/3，单线程 400 ms，多线程 0 ms | 后处理并发与让行时间。有效核数取亲和性、可读 cgroup v2 各级配额与 v1 CPU 配额的最小值 |

### DiT、通信与解码

| 变量 | TP2 默认值 | 范围与用途 |
|---|---|---|
| `H3_NZ`、`H3_PAD_256`、`H3_CHAIN`、`H3_STEP_FAST` | 1 | NZ 布局、256 对齐、块链、逐步输入输出融合 |
| `H3_ADALN_HOST`、`H3_REPLICATE` | 1、0 | AdaLN 主参数驻 CPU，固定时间步投影表驻 NPU，复制路径仅限单图 |
| `H3_ASCENDC`、`H3_ASCENDC_PACK`、`H3_ASCENDC_GATE_P2P` | 1 | 启用自定义内核、打包、双 die 门控 |
| `H3_ASCENDC_GATE`、`H3_ASCENDC_UNPACK` | 0 | 独立门控、解包内核 |
| `H3_LASER`、`MINDIE_SD_FA_TYPE`、`H3_LASER_IO`、`H3_LASER_HP` | 1、ascend_laser_attention、1、0 | MindIE 稠密注意力路径、后端、读写布局及可选高精度模式 |
| `H3_DIT_ROPE`、`H3_QKV_PIPE`、`H3_QKV_PACK_FUSE`、`H3_SP_HALF` | 1、1、1、0 | 旋转位置编码、投影流水、融合打包、可选双分区 |
| `H3_M12_FA`、`H3_M12_MODE` | 1、35124 | 首选 M12 稠密注意力及调度模式。多文档发射要求 35124，逐图发射被拒时退回原稠密注意力 |
| `H3_CATLASS_QKV_PACK`、`H3_CATLASS_FC1_SWIGLU`、`H3_CATLASS_OUT_FC2` | 1 | QKV 打包、FC1 激活融合、OUT/FC2 投影。M25 需 `H3_REDUCE_CHUNKS > 1` 且 `H3_CATLASS_FC1_SWIGLU=1`。`H3_SP_HALF=1` 时关闭这三项打包 |
| `H3_STRASSEN_QKV`、`H3_STRASSEN_FC1` | 1 | 适配形状下的稠密 Strassen-Winograd 投影 |
| `H3_FAST_SWIGLU`、`H3_CMO_PREFETCH` | 0 | 前者无插件消费者，后者由启动器强制关闭 |
| `H3_GATE_PAD`、`H3_GATE_OVERLAP`、`H3_REDUCE_CHUNKS` | 1、1、12 | 块链填充门控、通信重叠及基础分块数，分块依赖 TP2 和 NZ |
| `H3_P2P_GATE`、`H3_P2P_TAPER`、`H3_P2P_AIV_THROTTLE` | 1 | 点对点门控、尾块调整、向量核限流。普通 P2P 默认按行数分块，4K 的 B=2 实际 OUT/FC2 为 4/5 块，B=3 为 6/6 块 |
| `H3_P2P_CHUNKS_B1`、`H3_P2P_CHUNKS_B2`、`H3_P2P_CHUNKS_B3` | 2、3、4 | 普通 P2P 单图、双图、三图及以上的名义块数，至少 1。影响预热，关闭 taper 或行数 ≤20000 时用于均分 |
| `H3_P2P_CHUNKS_B2_OUT`、`H3_P2P_CHUNKS_B2_FC2` | 继承 B2（3） | 双图投影各自覆盖 |
| `H3_P2P_CHUNKS_B3_OUT`、`H3_P2P_CHUNKS_B3_FC2` | 继承 B3（4） | 三图及以上投影各自覆盖 |
| `H3_PEER_HBM`、`H3_PEER_HBM_SIO`、`H3_PEER_HBM_MAX_ROWS` | 1、1、51200 | 依赖 P2P 与 AscendC 双 die 门控，启用对端显存、SIO 及缓冲行上限。两端 AIV 数或行上限不一致时退出 PeerHBM，分块数限 1–20 |
| `H3_PEER_CHUNKS_B1_OUT`、`H3_PEER_CHUNKS_B2_OUT`、`H3_PEER_CHUNKS_B3_OUT` | 8、16 或 14、16 | 双图 OUT 在可用 AIV ≤ 40 时请求 16 块，超过 40 时请求 14 块 |
| `H3_PEER_CHUNKS_B1_FC2`、`H3_PEER_CHUNKS_B2_FC2`、`H3_PEER_CHUNKS_B3_FC2` | 6、18 或 10、20 或 10 | 双图 FC2 在可用 AIV ≤ 40 时请求 18 块、超过 40 时 10 块；三图 FC2 在 AIV ≤ 40 时请求 20 块（small-last taper）、超过 40 时 10 块 |
| `H3_PEER_OUT_AIV`、`H3_PEER_OUT_TAPER`、`H3_PEER_FC2_AIV`、`H3_PEER_FC2_TAPER` | 单图 16/1/8/0；三图 OUT 16/0，FC2 为 8/1（≤40 AIV）或 10/1（>40 AIV） | 中段 AIV 数与变宽分块开关，双图默认值见 M56d。末块使用全部可用 AIV |
| `H3_PEER_TAPER_OUT`、`H3_PEER_TAPER_FC2` | 继承对应投影的 TAPER 设置 | 仅在双图时优先覆盖对应开关 |
| `H3_TILE_CHUNK`、`H3_TILE_BATCH`、`H3_ROWS` | 32、8、1 | 每 rank 分块、分批上限、按行拼图 |
| `H3_VAE_IMG_PAR`、`H3_VAE_P2P` | 1 | 图像并行及解码结果传输 |
| `H3_VAE_SPLIT_LINEAR`、`H3_VAE_FUSION`、`H3_VAE_FULL_BATCH` | 1 | 启用分块线性层支持与融合，默认整批投影，历史八分投影仅为后备 |
| `H3_VAE_GRAPH`、`H3_VAE_RMS_NORM`、`H3_VAE_SWIGLU` | 1 | 解码图重放、RMS 归一化及激活融合 |
| `H3_VAE_QKV_PACK_FUSED`、`H3_VAE_FA261`、`H3_VAE_W1_SWIGLU` | 1 | 融合 QKV、对应形状的 H3VaeFA261 稠密注意力及 W1 激活 |
| `H3_VAE_OUT_RESSCALE`、`H3_VAE_W2_RESSCALE` | 1 | OUT、W2 投影与残差缩放融合 |
| `H3_VAE_STITCH` | 1 | 满足 4K 解码条件时打包 21×21 个潜变量窗口并按原顺序拼接 |
| `H3_VAE_W1_PRELOAD4` | 1 | 在 20/24 AIC 上为融合 W1 启用四槽预载，设为 0 恢复双槽 PingpongBias |
| `H3_VAE_POST` | 1 | 在满足拼接条件的 4K 图像组批解码中融合原始 RGB 转换，设为 0 保留独立后处理 |

### 计算、精度与隔离边界

官方 4K 配置按请求执行完整 6 步、全部 50 层、全部有效 token 和稠密注意力。保留调用方的提示词、尺寸、种子和引导参数。权重来自官方模型，QKV/FC1 象限、NZ、VAE 通道交织与分片仅做可逆重排，可从原始权重逐位重建。无训练、改权、剪枝、稀疏化或有损权重。零量化，包括算子内部临时量化、INT8、FP8、MXFP8 和动态量化缩放。运算顺序及浮点舍入会影响输出。

每个请求独立构造打包信息。配对去噪要求引导系数为 1 且步数匹配模型时间表。`H3_STEP_FAST=1` 时 B=1/2/3 的 6 步均执行 `condition_proj` 与 `token_refiner`，不跳过神经网络层。仅在当前批次内复用静态 `rope_table` 与连续 `copy_` 的区间信息，退出时在 `finally` 中清除。

`H3_ADALN_HOST=1` 将 AdaLN 主参数移到 CPU。启动时在 NPU 为冻结的 sigma 网格预填 6 组投影常量。快速查找仅使用预填项，按 IEEE-754 FP32 位模式和设备精确匹配并核验权重签名。签名变化时清表，未命中时按完整嵌入摘要与双端投票处理，运行时提示不写入快速表。

| 模块 | 数值路径 |
|---|---|
| 文本编码、图像组批、DiT 放置 | Qwen 使用 BF16 激活和权重，矩阵乘 FP32 累加。CPU 生成噪声，FP32 视频输入与 `video_patch_proj` 保持 FP32，写入嵌入时转 BF16。只复用与请求无关的固定时间步 AdaLN 表。 |
| R24 QKV、M9 FC1/SwiGLU、M25 OUT/FC2 | BF16 乘数、FP32 矩阵累加，Strassen 和差为计算期中间量。QKV 预载用四槽，FC1 的 20/24 AIC 调度分别为 SW=6/5。逐图限定读写并计算尾行。每图有 `n >= 256` 行时，原生 bounded 路径的半区行数（half-m）为 FC1 `16 * ceil(n / 32)`、QKV `ceil(n / 2)`。仅旧版非 bounded 后备路径使用 `floor(n / 256) * 128`。 |
| M12、DiT RoPE、LASER I/O | `H3_M12_FA=1` 的 M12 路径（`v_fp16=2`）只将标准 `1/sqrt(128)` 折入 Q，不做 `1/256` 缩放。Q/K 为 BF16，V 和概率为 FP16，QK、PV 用 FP32 累加。`m12_fa.cpp` 的块内最大值、指数、局部和及 PV 部分结果以 FP16 暂存，在线跨块合并使用 FP32。仅上游 MindIE LASER 后备路径（如 `H3_M12_FA=0`）对 V 打包和还原分别使用 `1/256` 和 `256`。 |
| TP2、块链、AscendC 门控与逐步融合 | `ascendc_ops.cpp` 将双端 BF16 部分结果转为 FP32 相加，再舍入至 BF16，门控与残差保留 BF16 舍入边界，RMS 归约与调制用 FP32，末层 FP32 交给 PDD。侧流等开始或就绪事件，主流等完成后复用缓冲区。去噪退出时清理逐请求状态。 |
| VAE 投影、归一化和解码 | QKV、W1/SwiGLU、OUT、W2 用 BF16 输入和权重、FP32 累加及偏置，RMS 用 FP32 归约，残差乘加分步舍入到 BF16。H3VaeFA261 用 BF16 QK、FP16 分数暂存，`vae_fa261.cpp` 在完整的填充行上执行 FP32 softmax，以一次 Newton 迭代精化分母倒数。FP16 概率与 V 做 PV，两次矩阵乘均 FP32 累加，输出 BF16。 |
| 启动器、构建脚本、队列、共享内存与响应 | 调度与传输不改变模型精度。最终 RGB 转 uint8，无损 PNG 和 Base64 传输。`direct_png.py` 仅在主机 CPU 通过 ctypes 调用 `pack_rgb.c`，设备算子经 C++ 队列桥接，不使用设备 ctypes。 |

运行时按设备缓存 `get_device_limit()` 配额，调用 `torch.npu.set_device_limit` 后清空缓存。发射核数取硬件上限与配额的较小值，适配 20 AIC/40 AIV 与 24 AIC/48 AIV。M9、M12、R24 Strassen、VAE 按限额发射，工作区可按硬件上界分配，核内按 `GetBlockNum()` 分工。普通 R24 按配额分配工作区并传入相同的发射核数。Qwen 在双端满足条件时预捕获 B=3 的 128/256/384/512 桶，B=1 独立预捕获 128/256 桶，未命中可触发捕获。所有批量（含 B=1）均以全零输入捕获。VAE 预热 32 块。重放覆盖输入并复制输出，不跨请求缓存结果或特征。正式请求是否零新增捕获取决于实际日志。

### main (R59-s1) 在 R57-final 基础上新增的 4 项零误差（0-bit）优化

以下 4 项均不改变任何算子精度与数值路径（100% 纯 BF16/FP16 + FP32 累加，与 R57-final 逐位等价）：

- **M12 FA `EB_512`（`plugin/m12_fa.cpp`、`plugin/pv_matmul_m12c.hpp`）**。PV 矩阵乘启用 `ENABLE_UNIT_FLAG` 硬件流水同步，AIV 侧在末 chunk 写出后提前触发 `CrossCoreSetFlag` 并精简多余 `PIPE_V` 屏障，与原 M12 输出 `0-bit` 一致。
- **R57f（`plugin/m9_fc1.cpp`、`plugin/preload_next_layout.hpp`、`plugin/catlass_fc1.py`）**。Strassen-Winograd FC1 跨乘积、跨 tile 与跨 band 预载下一块 `A` 布局，消除排水空泡，与原路径 `0-bit` 一致。
- **R58b2（`plugin/tp_overlap.py`）**。按可用 AIV 配额（`≤40` / `>40`）自适应选择 B=3 批量的 PeerHBM 分块与中段 AIV 调度（OUT `16/16/0`，FC2 在 40 AIV 为 `20/8/1` small-last、48 AIV 为 `10/10/1`），`0-bit` 一致。
- **M57a（`plugin/fast_json.py`、`plugin/step_fast.py`）**。4 MiB 分片流式 Base64 JSON 响应与向量化 CPU 位置区间构建，降低主机侧开销，`0-bit` 一致。

### main (R59-s1) 继承的 R57 变更

R57 的稠密主干矩阵乘保持 100% BF16/FP16 输入与 FP32 累加，保留原模型的 FP32 投影。以下五项变更均不引入量化或近似计算。

- **M56d**。PeerHBM 按可用 AIV 配额选择双图计划（20000 < 行数 ≤ 35000）。以下依次列出请求块数、中段 AIV 数和 taper。20 AIC / 40 AIV 时，OUT 为 `16/16/1`，FC2 为 `18/8/1`。24 AIC / 48 AIV 时，OUT 为 `14/20/0`，FC2 为 `10/8/0`。按 256 行对齐后实际块数可能较少，例如 33056 行在 48 AIV 下的 OUT 生成 13 块。每个乒乓缓冲区有 20 个就绪通知槽，Python 的 `_PEER_MAX_CHUNKS` 与扩展的 `PEER_MAX_CHUNKS` 均为 20。
- **R57b**。生产路径 `strassen_fc1` 使用 Preload，按核与 QKV 复用四槽工作区。每槽通过跨核标志同步读写，融合 FC2 预处理的 `strassen_fc1_apre` 保留双槽。
- **M49n2**。将单图 441 个重叠窗口打包为独立连续的块。解码后，`H3VaeStitch441` 在 FP32 下精确沿用原拼接顺序，先纵向、再横向混合 64 像素重叠区，交点处横向混合读取原始左块。
- **M49o2**。满足 4K 原尺寸及模型均值、标准差检查时，`H3VaeStitchRgb` 沿用先纵后横的 FP32 拼接顺序，融合原有像素变换并直接写出 HWC 格式的 `uint8` RGB。TP2 等待传输完成后按奇偶顺序交错写入同一张图的连续存储，满足布局条件时复用块视图。
- **R57c6**。仅在 20/24 AIC 的融合 W1 默认使用变体 40。矩阵乘以 FP32 累加，结果写入四槽 BF16 工作区，再在向量核上以 FP32 加偏置并在 SwiGLU 前舍入到 BF16。与双槽路径的舍入位置不同。QKV、OUT 和 W2 的默认调度保持不变。

### R59-s1 开发机复核

生产与回归代码在 1、8、16 核独立空缓存中分别冷构建 5/5 个扩展，耗时 164.148、64.900、56.883 秒。完整测试套件运行 423 项通过，0 失败，0 跳过。

通过 `start.sh` 启动服务，客户端与服务端使用相同 CPU 亲和性。每组预热 1 张，随后并发 5 请求生成 15 张不同的 4096×4096 图像。下表为开发机模拟结果，正式计时不含服务启动和预热（其中 1 核组含独立空缓存冷编译，8 核组复用预编译缓存）。

| CPU 核数 | 服务就绪 (s) | 15 张耗时 (s) | 平均 (ms/图) | 全程峰值 HBM (MiB，die 0/1) | 正式阶段峰值 HBM (MiB，die 0/1) | 峰值 RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 111.227 | 161.743 | 10782.851 | 62618 / 62323 | 58192 / 57899 | 51.162 |
| 1 | 393.258 | 164.924 | 10994.902 | 62619 / 62325 | 58192 / 57897 | 51.139 |

两组均通过全部检查。Qwen/VAE 预热捕获 12/2 次，正式阶段新增 0/0 次。各有 16 次 HTTP 200 和 16 张有效 PNG，服务正常退出，无残留进程。跨 CPU 比较 16/16 张 PNG 字节一致。两组分别对照 R57（`c9662e7`），16/16 张 RGB 逐位一致，PSNR 为正无穷。相对 R55 的 16 张 RGB PSNR 最低 54.085 dB，平均 55.306 dB。

### 官方平台评测记录与合规自查（规则 I.1–I.5、II.1–II.4）

- **官方平台最终成绩（`R59-s1`，提交 `355606b`）**：最终榜单得分 **`65.944`**（按官方评分公式 `Score = 100 - T_15 / 6` 折算 15 张正式耗时约 **`204.34 s`**、单图约 **`13.62 s`**、吞吐约 **`4.40 张/分钟`**）。`R59-s1` 在 `R57-final` 基础上仅叠加 4 项 `0-bit` 优化；开发机 `1+15` 实测 16/16 张 4K RGB 与 `R57-final`（官方 `CLIPScore = 0.389882`）逐位一致（`PSNR = inf`），8 核端到端耗时由 `162.567 s` 降至 `161.743 s`（`-0.824 s`）。
- **官方平台明细日志留档（`R57-final`，提交 `318958c`）**：
  - **精度评测（CLIPScore）**：平均 **`0.389882`**（达标门槛 `≥ 0.375`），10 题明细：`anime-0341` `0.356910`、`concept-art-0468` `0.481736`、`paintings-0102` `0.263180`、`photo-0680` `0.378420`、`landscape-0001` `0.377901`、`still-life-0001` `0.394986`、`animals-0001` `0.376701`、`architecture-0001` `0.450734`、`illustration-0001` `0.422514`、`objects-0001` `0.395740`。
  - **性能评测（AI Perf）**：预热 1 张、正式 15 张，正式耗时 **`206.946 s`**（吞吐 `4.348 张/分钟`，平均请求延迟 `63420.31 ms`，P50 `68835.49 ms`，P95 `69103.63 ms`，请求错误 `0`，16 张 `50,339,652 B` 无损 PNG），官方得分 **`65.509`**。
- **规则 II.1–II.4 逐项声明**：
  1. **权重格式与布局（II.1）**：仓库不含任何模型权重或离线转换权重；DiT QKV/FC1 象限切分、`FRACTAL_NZ` 及 VAE 98 线性层重排均在启动或首次加载时直接由官方挂载权重在线无损生成，逆变换可逐位（0 ULP）还原官方权重。
  2. **算子与精度（II.2）**：全程保持官方基线 BF16/FP16 输入与 FP32 累加，保留模型原生 FP32 投影；严格零量化（无 INT8/FP8/MXFP8、无权重量化、无动态量化、无算子内部临时量化）；上表已列出所有修改模块及数值路径。
  3. **通用缓存与框架（II.3）**：仅复用与具体请求无关的算子编译产物（`H3_ASCENDC_CACHE`、`H3_PNG_CACHE`）、固定时间步 AdaLN 常量表以及全零输入捕获的 Qwen/VAE NPUGraph（每次重放覆盖输入并复制输出），绝不跨请求复用提示词、噪声、特征或结果。
  4. **服务与后处理（II.4）**：`start.sh` 一键启动标准 OpenAI 兼容文生图服务，全部 111 个 `H3_*` 环境变量及默认取值、生效范围均已在上文披露；全程按请求执行 6 步 50 层稠密计算并输出 4096×4096 无损 PNG。

## R56b 及之前历史版本归档

以下实验、默认值和测量结果均按当时版本保留。当前运行配置与精度以上述 R59-s1 说明为准。

**R56b** 面向一张 A3、两个逻辑 die、各 64 GiB HBM。[单图权重放置实验](experiments/v08/README.md) 对比主机文本层数和显存占用。[v0.7 Attention 与 DiT 实验](experiments/v07/README.md)记录算子计时、完整出图和数值验证。历史对照见 [v0.6 通信与融合](experiments/v06/README.md)、[10 层双缓冲](experiments/prefetch/README.md) 和 [v0.4 并发实验](experiments/README.md)。

本分支参考 Ascend/model-agent 公开竞赛 PR 的调度思路。以下 PR 在本地快照中均为开放状态，代码库根许可为 BSD-3-Clause。这里独立实现文生图逻辑，未复制 PR 源码或使用其成绩。

| 参考 | 快照提交 | 在本项目中的应用 |
| --- | --- | --- |
| [ddplys #8588](https://gitcode.com/Ascend/model-agent/merge_requests/8588) | `dc26cac8b60321569d611cd6d9255f7aa56d491d` | 等到下一组本地 VAE 解码结束再等待上一组通信 |
| [weixin_48871913 #8659](https://gitcode.com/Ascend/model-agent/merge_requests/8659) | `05acbb52bc3465d8b9dcf72379336d0472181372` | 直接写入发送区，用接收缓冲区视图还原顺序，避免合并后再整块拷贝 |
| [Bug_Factory_w #9057](https://gitcode.com/Ascend/model-agent/merge_requests/9057) | `174cdc456c65a3cd44a6c6d936ffb6dc960f27b6` | 只清零双 die 分配不齐时的空槽，保留有效块的完整写入 |

服务使用 vLLM-Omni 和评测机挂载的官方权重。双设备时，DiT 全程驻留 NPU，单图模式的文本解码层默认全部驻留 NPU。VAE 将同一张图片的同形分块合批解码，再按行合并相同宽度的接缝计算。仓库不含模型权重、预生成图片或预编译产物。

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

### R55 双 die 默认路径与复核（规则 II.1–II.4）

1. **权重与精度**。使用官方权重。BF16 象限与 NZ 布局均可逐位还原，矩阵乘使用 BF16/FP16 输入和 FP32 累加，保留原模型的 FP32 投影。无量化或有损权重。浮点运算顺序变化可能影响舍入。
2. **完整计算与隔离**。每图执行 6 步、全部 50 层及所有有效 token 的稠密注意力。沿用 R52 的逐图半区边界与尾行处理，不剪枝、不跳步、不跨请求复用特征或结果。
3. **R55b 通信与核数**。`tp_overlap.py` 的双图 PeerHBM 默认分块参数为 OUT 16、FC2 14。QKV、M25、FA 调度及向量核预算通过 `get_device_limit()` 限定可用核数，查询失败时采用硬件核数。FA 原生发射与共享工作区仍按硬件上限分配。侧流在主流事件后写入，主流等待完成事件再复用缓冲区。
4. **M50b/M51 投影**。`m9_fc1.cpp` 的 FC1_APRE 融合分支使用 `MmadAtlasA2Preload<true>`。M25 仅在 FC2（K=7168）且可用 AIC 不超过 20 时预取并按分块交替遍历 N 方向（蛇形 L2 访问）。其余 FC2 及所有 OUT（K=3584）使用 Pingpong。
5. **M49 解码与构建**。在 20/24 AIC 上，VAE OUT 可直接读取连续 BNSD 注意力输出，NZ 格式的 QKV、W1 和 W2 按核数选择分块。`plugin/vae_build.sh` 优先调用 `$root/aarch64-linux/bin/bisheng`，该文件不可执行时从 PATH 查找编译器。启动器编译五个扩展，推理进程只加载。
6. **图捕获与后处理**。预热时用全零输入捕获 Qwen 四个序列桶和 VAE 32 块解码图，每次重放覆盖输入。`fast_json._workers()` 按 CPU 亲和性及 cgroup 配额选择线程，支持嵌套 cgroup v2。默认三图合批时，1–2、3–5、6–16 个可用 CPU 分别使用 1、2、3 个线程。单线程默认等待窗口 400 ms，多线程为 0 ms，输出无损 PNG。
7. **复现**。服务与客户端分别在同一组 CPU（0 或 0–15）上运行。按上文启动，先预热一张 4K 图片，再以并发 5 发送 15 个不同请求。核对 16 张 PNG、参考图 PSNR、分阶段 HBM、后处理线程数和等待窗口，以及正式阶段 Qwen 与 VAE 新增捕获数均为零。

### R53 双 die 默认路径（规则 II.1–II.4）

- **M44 输入与输出**。默认启用 `H3_STEP_FAST=1`。`plugin/step_fast.py` 保持 `video_patch_proj` 每步使用严格 FP32 输入和投影，写入 BF16 嵌入时才转换。打包图像逐步执行文本细化，校验文本和图像行区间互不重叠且在界内，只对填充间隙写零。`plugin/block_chain.py` 通过 `ascendc_queue.cpp` 调用 `ascendc_ops.cpp` 的 AIV_ONLY 内核 `H3BoundaryNorm`，融合首层 AdaLN 的归一化与调制。末层将门控残差、最终 RMSNorm 与调制合并，保留 BF16 舍入边界，再将 FP32 输出交给原有 PDD 投影。形状、索引或输出头不匹配时保留原路径。
- **M45d 解码**。`plugin/vae_ascendc.py` 默认启用 `H3_VAE_OUT_RESSCALE=1` 和 `H3_VAE_W2_RESSCALE=1`。`vae_fusion.py` 无损重排 OUT、W2 的 BF16 权重为可逆 NZ 布局，偏置扩展为 FP32。`vae_queue.cpp` 在当前流提交 `vae_fused_gemm.cpp` 的 `H3VaeProjResScale`。各行列块并行投影，配对向量核完成模型自带的逐通道残差乘加，乘积与和分别按 BF16 舍入。双缓冲槽通过跨核标志同步后复用。`vae_ops.cpp` 的 `H3VaeRmsOnly` 以 FP32 归约，按需为相邻子层计算 RMSNorm。
- **精度与隔离**。保留原模型指定的 FP32 投影，稠密主干使用 BF16/FP16 和 FP32 累加。每图完整执行 6 步、全部层与有效 token，不量化、不做二次幂或逐行缩放、不稀疏化、不跨请求缓存。沿用全零输入预热捕获和每次重放前覆盖输入的流程，正式阶段要求 Qwen 和 VAE 捕获数均为零。核数由设备查询和运行时限额决定，按 `GetBlockNum()` 分工，不写死 AIC/AIV 数。通过 `tests/test_m44_dit_misc.py` 复核逐图扰动、填充和精度，通过 `tests/test_m45_vae_w2_resscale.py` 检查 NZ 权重逐位还原。

### R52 双 die 默认路径（规则 II.1–II.4）

- **M38c 逐图处理尾行**。在 R51 的增量 `strassen_prep`、`ws_a_fc2` 和 20 AIC 双图/三图 QKV `(1,6)` 调度上，`plugin/catlass_fc1.py` 与 `plugin/catlass_qkv.py` 向队列传入每张图的真实行数 (n)。当 `n >= 256` 时，原生 bounded 路径的 FC1 半区取 `16 * ceil(n / 32)` 行，QKV 半区取 `ceil(n / 2)` 行。`m9_fc1.cpp`、`r24_qkv.cpp` 在每张图内限定上、下半区的读取和写回。奇数行或不满块时缺失的配对行按零处理，所有有效行均参与计算。支持的 4K Strassen 路径省去单独的 `fc1_tail` 和 QKV `mode=2` 尾块发射及每层合计约 269 MB 的权重重读。无准备状态的首层 QKV 仍用 `mode=3`。下文 R51 的半区向下取整公式仅适用于旧版队列。
- **M42/M42f 解码**。默认 `H3_VAE_W1_SWIGLU=1`、`H3_VAE_QKV_PACK_FUSED=1`。`plugin/vae_w1_swiglu.cpp` 的 `H3VaeW1SwiGLU` 融合 W1 投影与 SwiGLU，`plugin/vae_fused_gemm.cpp` 的 `H3VaeQkvPackFused` 融合 QKV 投影、Q/K 归一化、RoPE 和输出排布。两者使用 CATLASS `MIX_AIC_1_2`，`vae_ops.cpp` 合并向量访存。`vae_ascendc.py` 对这三个源文件、`vae_queue.cpp` 和 `vae_build.sh` 计算 SHA-256 缓存键，启动时由 `launch.py` 构建并加载 `_h3_vae_ext.so`。设备和运行时限额共同决定发射核数，使用 `GetCoreNumAic()`、设备 AIV 查询和 `GetBlockNum()`，不固定 20/24 AIC 或 40/48 AIV。
- **精度与复核**。新投影使用 BF16 输入及权重、FP32 累加。NZ 权重重排可逆，`tests/test_m42_vae_w1_swiglu.py` 对 W1 和 QKV 逆变换逐位检查（0 ULP），该结论仅针对布局。`tests/test_m38_zero_tail_reload.py` 检查奇数行、尾部补零及扰动单图后的其他图逐位一致性。全程保留稠密注意力、6 步、全部层和有效 token，不量化，不做二次幂或逐行缩放，不做跨请求缓存。延续 R51 的全零输入 NPUGraph 预热，正式阶段要求 Qwen 和 VAE 新捕获数均为零。核对日志中的 `W1+SwiGLU active` 和 `QKV+Pack active`。

### R51 双 die 交付路径与复核（规则 II.1–II.4）

1. **计算与权重**。在下述 R44b 基础上保留每图完整 6 步、50 层、全部有效 token 和稠密注意力。矩阵乘用 BF16/FP16 输入、FP32 累加。QKV、FC1 的 BF16 象限打包与 VAE 的 NZ 转换仅重排权重，逆变换可逐位恢复。Strassen 的临时和差仅在计算时形成，运算次序和 BF16 舍入可能改变输出。不量化、不保存有损权重、不引入动态或二次幂缩放，不复用跨请求特征。
2. **M36g/h/i 注意力**。默认 `H3_M12_FA=1`、`H3_M12_MODE=35124`。`plugin/qk_matmul_m12.hpp` 用 UnitFlag 同步 QK 的 MMAD 和 Fixpipe。`dit_io.py`、`catlass_fa.py` 校验每图有效长度和填充区，默认 `H3_WAVE=3`，两图或三图在一次发射中各自计算 QK、softmax 和 PV。`m12_fa.cpp` 按图内边界写 BSND 并在核内清零尾部，Q/K 为 BF16，V 和概率为 FP16。单图或批处理条件不满足时仍逐图计算。M36i 额外检验四文档内核的尾部和隔离。队列桥接由 `m12_queue.cpp` 完成。
3. **R47/48/50b 投影与通信**。默认 `H3_CATLASS_QKV_PACK=1`、`H3_CATLASS_FC1_SWIGLU=1`、`H3_CATLASS_OUT_FC2=1`。在 `catlass_qkv.py`、`r24_qkv.cpp` 和 `catlass_fc1.py`、`m9_fc1.cpp` 中，20 AIC 的双图和三图 QKV 使用 `(1,6)`，单图用 `(3,4)`，24 AIC 用 `(2,3)`。此处旧版非 bounded 后备路径逐图取半区行数 `floor(n / 256) * 128`，尾行完整计算。当前原生 bounded 路径在 `n >= 256` 时，FC1 取 `16 * ceil(n / 32)`，QKV 取 `ceil(n / 2)`。`H3_WAVE>=4` 时实际超过三图的布局退出三图 Strassen 路径。默认 `H3_P2P_GATE=1`、`H3_ASCENDC_GATE_P2P=1`、`H3_PEER_HBM=1`。`tp_overlap.py` 在每个分块的配对行就绪后增量执行 `strassen_apre`。多图 OUT IMA 在首块门控后准备 FC1 的 `bpre`，FC2 IMB 在首块门控前准备下一层 QKV 的 `bpre`，均使用重叠阶段的 AIV 数。侧流先等待主流开始事件或首块就绪事件，主流在复用工作区前等待完成事件。`block_chain.py` 在第 49 层 FC2 通过 PeerHBM 做 BF16 求和后执行门控。相关设备核与队列桥接见 `ascendc_ops.cpp`、`ascendc_queue.cpp`、`m9_queue.cpp`、`r24_queue.cpp`。
4. **R45d/49d 解码与启动**。默认 `H3_ASCENDC=1`、`H3_VAE_FUSION=1`、`H3_VAE_FULL_BATCH=1`、`H3_VAE_RMS_NORM=1`。`launch.py` 并行准备五个扩展。`vae_ascendc.py` 在 `H3_ASCENDC_CACHE` 下按源码和运行库版本加锁，调用 `vae_build.sh` 后原子发布，推理进程只加载。`vae_ops.cpp` 和 `vae_queue.cpp` 提供 AIV_ONLY 的 `H3VaeQkvNormRopePack` 与 `H3VaeResScaleRms`，使用 BF16 张量和 FP32 归约，按硬件与设备限额分配向量核。首次安装时核对 `VaeOps active (cores=...)`。默认 `H3_VAE_GRAPH=1`，`vae_fusion.py` 在预热中用 `torch.zeros_like` 捕获 32 块解码图，每次重放覆盖输入并复制输出。正式请求核对文本与 VAE 新捕获数均为零。`fast_json.py` 在单工作线程异步后处理时默认使用 `H3_POSTPROC_PACE_MS=400`，保留无损 PNG。


### R44b 双 die 默认路径与复核

1. **权重布局**。默认 `H3_STRASSEN_QKV=1`。每个 TP2 分片在 Q、K、V 各自的 28 个头内按 14+14 拆分，输入通道按 2688+2688 拆分。四个象限按 nZ 布局存储，`plugin/catlass_qkv.py` 的 `unpack_strassen(pack_strassen(w))` 可逐位还原 BF16 权重。
2. **QKV 计算**。第 0 层没有上一层的预处理状态，走精确 nZ 投影 `mode=3`。后续 49 层可将准备工作与上一层 FC2 重叠，按图执行稠密 Strassen-Winograd 乘法，尾行单独完整计算。矩阵乘使用 BF16 输入与 FP32 累加。可逆性仅指权重布局，浮点加法顺序变化可能影响后续层舍入。
3. **FC1 计算**。默认 `H3_STRASSEN_FC1=1`，FC1 与 SwiGLU 融合。20 AIC 使用 `sw=6`，24 AIC 使用 `sw=3`。该参数控制计算块的调度顺序。保留全部通道与尾行，无量化或额外逐行缩放。
4. **文本预热**。默认 `H3_TEXT_GRAPH=1`。首次去噪结束后，若 TP2 两个 peer 槽位均已使用且 `ping` 为偶数，两个 rank 各自在预热 HTTP 返回前完成一次预捕获。每个长度 S（128、256、384、512）使用形状为 `[3,S,5120]` 的全零 BF16 输入与三轴 `0..S-1` 位置，不读取提示词、种子或请求特征。
5. **图重放**。同一文本模型的桶共用一个 `graph_pool_handle()`。双请求补到三行，序列向右补齐，每行独立做因果注意力。每次重放前覆盖输入与旋转位置表，执行全部 50 层，再复制有效输出。串行重放只复用图与缓冲区，不复用请求结果。条件不满足时沿用原有按需捕获或普通前向路径。
6. **完整推理**。每张图保留原有随机数、全部 token、全部 DiT 层与 6 步采样，输出无损 PNG。不剪枝、不稀疏化、不做跨步特征复用。下文 v0.x 各节为历史实验配置。
7. **复现**。按上节命令启动服务，将服务和客户端均绑定到 CPU 0，发送一次 4K 预热后以并发 5 发送 15 次请求。核对两侧各四条 `Qwen3-VL NPUGraph captured` 均在首次图片 HTTP 200 前出现，并分阶段记录 HBM。单项对照时分别在启动命令前设置 `H3_STRASSEN_QKV=0`、`H3_STRASSEN_FC1=0` 或 `H3_TEXT_GRAPH=0` 后重启。

### 通用实现
1. **加载与内存分配**。启动器依据 PyTorch 可见的逻辑 NPU 数量和调度器掩码选择并行度，不扩大设备可见范围。关闭多线程权重加载，减少分片同时驻留造成的内存峰值。框架启用 eager 执行和可扩展内存段，插件可在局部捕获 NPU 图。实际占用取决于容器配额和权重布局。
2. **文本编码器分层放置**。在 TP2 且设置正数 `H3_HOST_LAYERS` 时，插件在解码层构造时将指定数量的前部层分片直接分配到 CPU。沿用上游权重加载器完成切分、融合参数装载与完整性检查。首次放置时包装这些层，每次调用只将当前层参数和缓冲区原样送往计算设备，通过 `torch.func.functional_call` 运行原层。其余层保留在 NPU。主机层只参与文本编码，六次 DiT 前向无需反复搬运这些层。未增加每请求从磁盘重读权重的路径。
3. **VAE 接缝合并**。每块的位置与重叠区沿用官方网格。对同一行纵向接缝统一调用原生 `_blend`，再按相邻水平重叠宽度分组。水平左操作数始终取原始左块，保留四块交点的计算顺序。分块形状不齐或列数不足时回退到原生拼图。接缝合并保留分辨率、裁剪区和插值系数。
4. **数值约束**。沿用镜像的 DiT 和 Qwen3-VL BF16 路径、原有 FP32 累加和 PDD 输出头，以及官方 VAE 解码的 BF16 自动混合精度和 FP32 RoPE 频率。不量化、不剪枝、不跳步，不复用请求特征，不对提示词或种子做特判。启用 Laser Attention 时使用镜像内置的输入缩放与 FP16 中间计算，浮点结果可能改变。保留框架自身与输入提示词无关的时间步投影优化。

### v0.8 单图 AdaLN 与权重副本实验

[测试方法、逐图延迟、显存和回归结果](experiments/v08/placement/README.md)。两个实验开关默认关闭，仅适用于 TP2、`H3_NZ=1`、`H3_WAVE=1` 的固定权重推理。保留原始去噪步数和精度。

- `H3_ADALN_HOST=1` 按模型自带的 PDD 时间表预计算 51 个 AdaLN 投影。启动预热结束后，每个 die 释放 12.14 GiB 权重。CPU 保留两份分片，共需额外约 24.29 GiB 主机内存。新时间嵌入会触发重新计算。
- `H3_REPLICATE=1` 在每个 die 放置完整的图像输入、文本条件、时间输入与时间输出投影。每个 die 增加 57.45 MiB 权重，主干 Attention 与 MLP 继续使用 TP2。

### v0.8 单图计算优化

[单图阶段计时与分项实验](experiments/v08/single/README.md)记录了 101ac58 上的 4K 单图瓶颈、AI Core 采样和后续改动。两个样例、三轮无探针运行的单图均值为 14.282 秒。没有新增版本。

- `H3_QKV_PIPE=1` 使用四块本地 BF16 QKV 投影，独立 NPU 流对完成的行做 Q/K RMSNorm 和 RoPE。投影、写回与流间等待保持原始行顺序，Attention 读取前等待全部行就绪。只在单图调度、TP2、NZ 和 DiT 旋转优化启用时默认打开。
- `H3_GATE_PAD=1` 对门控残差、RMSNorm 和调制使用 5376 维紧凑读写。保留 BF16 残差舍入，只将平方项补到原 8192 维以保持 FP32 归约顺序。需要 Triton-Ascend 的 `insert_slice`。只在单图调度、TP2、NZ 和跨层融合启用时默认打开。
- 两个开关都可以单独设置为 0。对照原版 v0.8 可执行 `H3_GATE_PAD=0 H3_QKV_PIPE=0 bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image`。下文 v0.7 的两块 QKV 描述适用于未打开流水线的路径。

### v0.8 单图权重放置

双 die 逐张推理默认使用 `H3_HOST_LAYERS=0 H3_VISION_HOST=1`。文本编码器不再逐请求搬运解码层权重。Qwen3-VL 输入视觉塔的 Transformer 块、merger 和 DeepStack merger 在 CPU 完整加载并校验。纯文生图不会调用这些模块。输入含图像时，进入对应模块才传输权重并调用原始计算。首个 patch embedding、位置组件、文生图 DiT 和 VAE 保留在 NPU。视觉输入路径只做了合成模块回归，本轮 A3 性能测试限定纯文生图。

- 设置 `H3_WAVE=2` 时仍默认卸载 10 个文本层，为合批留出空间。指定正数文本层时默认关闭视觉模块按需传输。
- 显存余量不足时可设置 `H3_HOST_LAYERS=3 H3_VISION_HOST=1`，进一步减少常驻显存。设置 `H3_HOST_LAYERS=10 H3_VISION_HOST=0` 可恢复上一版权重布局。
- Triton-Ascend 可直接读取 48 维旋转半区，省去填充到 64 维所需的掩码，保留全部 96 个旋转维度与 32 个直通维度。

### v0.7 Attention 与 DiT

- **Attention 数据布局**。在 vLLM-Omni 确认使用 Laser 前缀路径后，沿用框架解析的 KV 有效长度。用 Triton 将每个头的 64 行一起缩放、转换为 BNSD 布局并补零。Q 保留全部行，K、V 只读有效前缀。继续调用容器内 MindIE-SD 的稠密 Laser 算子，沿用输入除以 256、缩放系数乘以 65536 和 V 的 FP16 工作格式。对连续 BF16 输出，一次完成裁剪、转回 BSND 及乘以 256。
- **DiT 投影与旋转**。TP2 单图 QKV 的本地 BF16 无偏置投影按行切成两块，直接写进同一输出张量。保留原生 NPU RMSNorm。每个 Triton 程序负责一个 token 的 28 个头，使用原始 BF16 位置表，以 FP32 旋转前 96 维，最后 32 维原样复制。MLP 第一层保留整块计算。
- **适用范围**。仅 TP2 且 `H3_NZ=1` 时默认启用。处理 28 头、头宽 128 的图像主干，短序列或不匹配的布局走原路径。需要容器中的 Triton-Ascend、torch_npu 和兼容的 MindIE-SD。首次使用需编译内核，测试报告单列预热时间。

设置 `H3_LASER_IO=0` 恢复原生 Attention 前后处理，设置 `H3_DIT_ROPE=0` 恢复原生 QKV 投影及旋转。两项同时关闭并恢复 10 个文本层卸载可复测 v0.6 的默认路径。

```bash
H3_HOST_LAYERS=10 H3_LASER_IO=0 H3_DIT_ROPE=0 bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image
```

### v0.6 双 die 投影与跨层融合

DiT 的注意力输出和 MLP 下投影使用 TP2。长序列的矩阵乘按行切分，分块起点对齐 256 行，末块覆盖余下的全部 token。每块直接写进最终输出的独立行区间，立即发起异步 HCCL AllReduce。下一块计算可以和上一块通信重叠。等全部归约完成后直接返回，省去拼接。仅用于 NPU 推理中连续、至少 16384 行、无偏置的未量化 BF16 分片。其余沿用框架路径。

在 50 层主干中，将每层 MLP 结束处的残差更新交给下一层的首个 RMSNorm 和 AdaLN 一起执行。使用镜像自带的 `indexed_gate_rms_norm_scale_shift`，在原位置将残差舍入至 BF16，再以 FP32 归一化。第一层单独做入口归一化，最后一层单独更新残差。每步合并 49 处，6 步共 294 处。带有 ControlNet 输入时回到原生层调用。各层仍按依赖顺序执行。

v0.6 默认使用 `H3_WAVE=1` 逐张处理请求，保留双 die 切分和前 10 层权重预取。两条公开请求同时到达时，首图用时 15.62 秒，双图 31.10 秒。改用 `H3_WAVE=2` 合批后，首图 30.75 秒，双图 30.88 秒。两种调度的像素结果不同。对照时可设置 `H3_REDUCE_CHUNKS=1 H3_CHAIN=0` 关闭两项计算与通信优化。

### v0.5 前 10 层权重预取

以 `H3_HOST_LAYERS=10 H3_PREFETCH=1` 为例。把文本编码器前 10 层的权重分片留在锁页主机内存，每个 rank 在文本前向期间申请两个可复用的 NPU 缓冲区。层号从 0 开始，偶数层用 A，奇数层用 B。第 0 层先传到 A，在计算流读取 A 的同时独立拷贝流将第 1 层搬到 B。随后交替使用两个位置直到第 9 层。每层的输出仍是下一层的输入，所有计算保持原顺序。

每次拷贝后记录 NPU 事件，计算流只等当前层的就绪事件。覆盖缓冲区前，拷贝流等待该位置上一轮的计算结束。请求返回或出现异常时，计算流等待未完成的拷贝。每次文本前向都重新搬运，不保留上一请求的状态。双缓冲涉及权重传输与计算，前一版 `H3_REDUCE_CHUNKS` 则作用于两个 die 之间的归约。

设置 `H3_PREFETCH=0` 关闭预取。未启用打包、锁页失败、不同层的数据类型不一致或主机层数少于 2 时沿用逐层传输。以下为复测命令。

```bash
H3_HOST_LAYERS=10 H3_WAVE=2 H3_PREFETCH=1 H3_REDUCE_CHUNKS=1 H3_CHAIN=0 \
  bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image
```

### v0.4 双请求合批与通信

双 die 共享一份 TP2 模型。vLLM-Omni 的请求调度器在收到兼容的同尺寸文生图请求时，最多收集两条，分别校验输入并按对应种子生成噪声。单请求、编辑任务和不兼容的请求使用原生单图路径。服务不创建额外请求。下列变量需要在启动前设置。

| 变量 | 范围及作用 |
| --- | --- |
| `H3_WAVE` | 默认 1，逐张处理。TP2 下可设为 2，启用请求级合批。 |
| `H3_WAIT_MS` | 双请求模式下的调度等待上限，默认 35 毫秒，可取 0 到 500，0 关闭主动等待。 |
| `H3_PAIR_TEXT` | 默认 1，两条纯文本请求右侧补齐，按批维做因果注意力，裁掉补齐位置。每个卸载层的原始 BF16 权重在同批内只搬一次。设为 0 逐条编码。 |
| `H3_REDUCE_CHUNKS` | TP2 且 NZ 开启时默认 4，单图和双图均使用。可选 2、3、4，设为 1 使用原生通信。 |
| `H3_CHAIN` | TP2 且 NZ 开启时默认 1，设为 0 禁用跨层融合。 |

双图时复用上游的 MiniMax H3 打包工具，单步一起执行两张图的稠密投影、MLP 和 TP 通信。文本细化器和主干注意力在每条请求的边界拆开 Q、K、V，分别传入真实长度与填充边界，再按原顺序拼回。两个请求各执行完整 6 步，独立 VAE 解码，每条返回一个 DiffusionOutput。没有跨请求复用噪声、嵌入或去噪结果。

改变批形状或后端可能改变浮点结果，需单独核验 CLIPScore。单图可用下列设置对照。

```bash
H3_WAVE=1 H3_PREFETCH=0 H3_REDUCE_CHUNKS=1 H3_CHAIN=0 bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
```

### A3 稠密计算实验

以下选项只在 TP2 默认开启。各 rank 使用同一份环境配置。

- `H3_NZ=1` 在首次去噪前将每个 DiT 块的 QKV、注意力输出和两个 MLP 投影权重转为 FRACTAL_NZ 布局。设为 0 保留镜像布局并关闭 v0.6 分块与跨层融合。
- 使用 `H3_HOST_LAYERS=10` 时会在编码前预取权重。每个 rank 的十层打包参数约 4.54 GiB。`H3_PIN=1` 优先将其分配在锁页内存，随后在计算流上发起非阻塞拷贝，原始 CPU 参数保持存活。锁页分配失败时使用普通主机内存。显存紧张时可将主机层数调回 20。
- `H3_LASER=1` 在未指定 `MINDIE_SD_FA_TYPE` 时选择镜像支持的 `ascend_laser_attention`。使用完整稠密注意力。上游将 Q、K、V 按 256 缩放以避免 FP16 中间值溢出，并相应调整注意力系数及输出。该路径和默认变长注意力存在数值差异。对照实验请先取消外部的 `MINDIE_SD_FA_TYPE`，再设 `H3_LASER=0`。

还原 v0.2 双 die 配置可执行

```bash
env -u MINDIE_SD_FA_TYPE H3_WAVE=1 H3_PREFETCH=0 H3_HOST_LAYERS=20 H3_LASER=0 H3_NZ=0 H3_PIN=0 \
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
| 2 | DiT TP2、文本编码器 TP2，逐张模式下文本层常驻 | 双 64 GiB 开发机已实测，采样值见下文 |
| 4 / 8 | 仅在资源允许且显式指定时采用 TP4 / TP8 | 权重常驻，使用原生并行 VAE 分块 |

默认最多使用两个可见逻辑设备。`H3_DEVICES` 或 `--devices` 可指定 1、2、4、8，但不能超过可见数量。`H3_HOST_LAYERS` 仅在 TP2 时允许设置为 0 至 50，调大可降低 NPU 权重占用，同时增加主机内存与传输量。0 关闭分层。`H3_ROWS=0` 恢复官方拼图，可在同一设备布局下单独对照。`PYTORCH_NPU_ALLOC_CONF` 默认 `expandable_segments:True`，保留外部设定。插件仅作用于本次服务进程及子进程。

### TP2 门控计算重叠

TP2 默认启用 `H3_GATE_OVERLAP=1`。当 `H3_REDUCE_CHUNKS` 至少为 2 且 `H3_GATE_PAD=1`、`H3_CHAIN=1` 时，独立 NPU 流在各分块完成 AllReduce 后执行门控残差、RMSNorm 和调制，与后续分块的投影重叠。设置 `H3_GATE_OVERLAP=0` 可关闭。

### TP2 VAE 分批线性计算

TP2 默认启用 `H3_VAE_SPLIT_LINEAR=1`。在 `H3_TILE_CHUNK=32`、`H3_TILE_BATCH=8` 时，VAE 每批最多解码 32 块，尾批为 28 或 29 块。关闭融合后，全部线性层按 8 块分组。关闭分批后，默认恢复原生 8 块解码。

TP2 默认随分批启用 `H3_VAE_FUSION=1`。NPU BF16 无梯度解码使用 FP32 RMSNorm、QK 归一化与二维 RoPE 融合，并将 98 个线性层的权重转为 NZ 格式。输入、FF w1 和输出整批计算，QKV、注意力输出和 FF w2 按 8 块分组。

启用 `H3_ADALN_HOST=1` 后，对两张公开 4K 样图进行 C=1 ABAB 测试，开关两组的 RGB 逐位一致（0 像素差异）。客户端平均耗时从 14.091 秒/图降至 13.820 秒/图（−270.5 ms/图），请求 HBM 峰值增加 2 MiB。

### TP2 QKV 打包

TP2 使用 LASER 且 `H3_QKV_PIPE=1`、`H3_DIT_ROPE=1` 时默认启用 `H3_QKV_PACK_FUSE=1`，在投影流水线内完成 RoPE 和 LASER 输入打包。以 FP32 为参照，`H3_LASER=1` 的平均误差为 `mean_err=1.77e-5`，原生 BF16 FA 为 `mean_err=2.30e-5`。

### 图片生成接口的 JSON 序列化

TP2 默认启用 `H3_FAST_JSON=1`，使用 orjson，仅处理 `POST /v1/images/generations` 的标准 Base64 图片响应。保留原始图片字节和全部元数据。字段未知、Base64 校验失败或返回文件流时沿用原生路径。设置 `H3_FAST_JSON=0` 可关闭。

## 验证记录

### v0.3 开发机自测（并发 1，历史对照）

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

| 官方指标 | 条件 | 最终评测状态 |
| --- | --- | --- |
| CLIPScore | 官方 10 题精度评测，门槛 ≥ 0.375 | `R57-final`（`318958c`）实测 **0.389882**（达标）；最终版 `R59-s1`（`355606b`）16/16 张 4K RGB 与其逐位一致（`PSNR = inf`）并已通过官方精度评测 |
| AI Perf 端到端耗时 / 得分 | 官方脚本、1 预热 + 15 正式、平台题库 | **`R59-s1`（`355606b`）最终官方得分 `65.944`**（按公式折算约 **`204.34 s`**）；`R57-final`（`318958c`）官方日志实测 **206.946 s**（`65.509 分`，0 错误） |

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

本地测试使用 torch、Pillow、uvicorn。缺少上游源码时会跳过源码契约、拼图和双进程对照。双进程测试需要可用的 Gloo 传输层。`H3_TEST_4K=1` 在 unittest 中启用完整尺寸合成像素对照，在完整测试套件中还启用需要昇腾 NPU 的算子和图捕获测试。该变量不参与服务启动。人工联调脚本会检查返回数量、PNG 完整性和尺寸，并把图片保存到 `runs/sample.png`。正式评测请另用官方 AI Perf 和 CLIPScore 脚本，保留同一提交的原始结果。

## 交付清单

| 文件 | 说明 |
| --- | --- |
| `start.sh`、`launch.py`、`serve.py` | 评测入口、并行参数、原生 HTTP 服务启动 |
| `plugin/` | 推理优化和离线插件注册信息，须保留完整目录 |
| `README.md` | 方案说明、环境变量全量披露、算子精度与合规声明、复现方法及开发机/官方评测记录 |
| `tests/`、`smoke.py` | CPU 回归、NPU 测试和可选单请求检查 |
| `benchmarks_r3/`、`benchmarks_r8/` | 开发用基准脚本，含本地模型及提示词路径，服务启动不使用 |
| `plugin/third_party/catlass`、`plugin/third_party/fa3` | 随仓库提供的华为 CATLASS 与 FA3 头文件，保留上游版权和修改声明。许可条款见各文件头（CANN Open Software License Agreement Version 2.0） |
| `experiments/` | v0.4 至 v0.8 公开样例实验、复现命令及测试状态 |

社区开源 PR 清单见上文「开源社区贡献（Upstream PRs）」一节。

## 技术参考

- [Ascend-SACT 的 MiniMax-H3-Image-NPU 文生图调用示例](https://ai.gitcode.com/Ascend-SACT/MiniMax-H3-Image-NPU) 使用权重路径作为模型名。这里使用评测镜像已有的实现，未套用其针对另一版本的补丁。

- [vLLM-Omni 初始模型支持](https://github.com/vllm-project/vllm-omni/pull/10120) 和 [昇腾部署配置](https://github.com/vllm-project/vllm-omni/blob/486ea32b732b278f2d1e0784021185932c34f2e3/recipes/MiniMaxAI/MiniMax-H3-Image-NPU.md) 提供了原生 pipeline、TP 和逐层卸载配置。
- [MindIE-SD 的 H3-Image 昇腾指南](https://github.com/Ascend/MindIE-SD/blob/dev/examples/minimax-h3-image/infer.md) 提供了权重布局和 A3 环境参考。
- [同赛题公开部署记录](https://gitcode.com/be_pinnacle1/minimax-h3-image-vllmomini) 提示了低内存下的权重加载风险。本实现只分层放置部分文本编码器参数，独立实现拼图优化，未采用其他项目的评测结果。
