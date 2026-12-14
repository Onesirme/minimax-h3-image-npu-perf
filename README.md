---
hardware: NPU
tags:
  - NPU
---

# MiniMax-H3-Image 昇腾 A3 文生图推理优化

[昇腾平台模型适配调优挑战赛 · 文本生成图片专题](https://competitions.atomgit.com/competition/2128344276733841409/publish)

本方案面向单张昇腾 A3（双逻辑 Die、各 64 GiB HBM，动态兼容 `Ascend910_9362` 20-AIC/40-AIV 与 `Ascend910_9382` 24-AIC/48-AIV），基于参考镜像 `quay.io/ascend/vllm-omni:minimax-h3-image-a3` 及官方挂载的 `MiniMax-H3-Image` 权重实现端到端离线推理加速。仓库不含任何模型权重、预生成图片或预编译产物。

---

## 合规声明与优化申报（对应赛题规则）

- **严格遵守禁止行为边界**：
  - 全部使用官方挂载权重，**零模型量化**（无权重量化、无激活动态量化、无算子内部临时量化）；
  - **零有效计算省略**：严格执行完整 50 层 DiT × 6 步稠密去噪、完整 50 层 Qwen3-VL 文本编码与完整 4K VAE 解码，无稀疏注意力、无跳层/跳步、无 Token Drop、无跨步特征缓存；
  - **零请求作弊与跨请求复用**：不识别 `session_id`/提示词/种子，每条请求均严格按各自 `seed` 使用 CPU 随机数生成器独立采样初始噪声并独立完成文本编码、去噪和解码，输出严格 `4096 × 4096` 无损 PNG（`50,339,652 B`）；
  - 仅在初始化/首次执行时复用与具体请求完全无关的编译产物和固定常量（6 步固定时间表 `pdd_sigmas` 对应的 `StepTable` AdaLN 常量及 `(text_len, h, w)` 几何位置打包索引 `_PACKED_CACHE`）。

### 1. 权重格式与布局转换说明（100% 运行时无损可复现）

所有权重布局转换均在服务启动/首次前向时直接从官方挂载的 BF16 Safetensors 权重在内存中无损生成，不在磁盘保存任何转换后权重副本，评审方直接运行 `bash start.sh --model-dir <官方权重路径>` 即可完全复现：

| 组件 | 转换方式 | 数值性质 | 源码位置 |
| :--- | :--- | :--- | :--- |
| DiT 50 层 200 个线性投影权重（QKV / Out / FC1 / FC2） | 从官方 BF16 ND 权重实时无损重排为昇腾 `FRACTAL_NZ` 及 CATLASS 分块布局（`FC1` 与 `QKV` 分别按各自 `pack_strassen` 无损排布为 4 个 `FRACTAL_NZ` 象限——其中 `QKV` 在 Q/K/V 各自 28 头内按 14+14 头与 K 维 2688+2688 切分，`unpack_strassen(pack_strassen(w))` 均逐比特 `0-ULP` 可逆；Winograd 线性组合均在单次前向于临时共享工作区在线生成并逐层覆写，不保存任何有损权重副本） | 数值无损（`0-ULP`） | `plugin/dual_die.py`, `plugin/catlass_qkv.py`, `plugin/catlass_fc1.py` |
| Qwen3-VL 50 层线性权重（`qkv_proj` / `o_proj` / `gate_up_proj` / `down_proj`） | 运行时调用 `torch_npu.npu_format_cast(..., 29)` 转为 `FRACTAL_NZ` | 数值无损（`0-ULP`） | `plugin/text_fusion.py` |
| 4K VAE Decoder 24 块 98 个线性权重 | 运行时调用 `torch_npu.npu_format_cast(..., 29)` 转为 `FRACTAL_NZ` | 数值无损（`0-ULP`） | `plugin/vae_fusion.py` |

### 2. 修改模块与实际计算精度 / 累加精度明细

| 模块与文件 | 优化内容 | 实际计算精度与累加精度 | 对照基线数值验证 |
| :--- | :--- | :--- | :--- |
| **DiT QKV + QK-Norm + RoPE + Pack (`M35d`/`R44b`)**<br>`plugin/r24_qkv.cpp`, `plugin/r24_queue.cpp`, `plugin/catlass_qkv.py`, `plugin/block_chain.py`, `plugin/tp_overlap.py` | **纯 BF16 14+14 头切分 N-Band Strassen-Winograd `QKV+QK-Norm+RoPE+Pack`**（动态按 `aicCoreNum` 选 `(nb=3, sw=4)` 适配 20-AIC / `(nb=2, sw=3)` 适配 24-AIC，复用 `catlass_fc1._strassen_ws` 零额外 HBM；Layer 0 无前序 `fc2` 时走精确 `mode=3` nZ 投影；Layer 1–49 的在线预处理经 `ev_start` 同步在上一层 `fc2` 旁路流重叠，尾行由 `mode=2` 完整精确计算，严格图内隔离） | 纯 **BF16 输入/权重**、**FP32 L0C 累加**、**FP32 Winograd 重组 / QK-Norm / RoPE**、BF16 Q/K 与 FP16 V 输出（**零量化**、零逐行动态缩放，代数精确双线性恒等式） | `pack/unpack diff_bits=0`；Layer 0 `mode=3` 与尾行 `0-ULP`；异构 B=3 `Q/K/V SNR=41.65/41.76/42.20 dB`；`img0/img2` **0-bit 跨请求绝对隔离**；20-AIC 单项 `-107.8 ms/img`；设 `H3_STRASSEN_QKV=0` 回退标准 CATLASS `r24_qkv` |
| **DiT Dense FlashAttention (`M12 FA 35124`)**<br>`plugin/m12_fa.cpp`, `plugin/catlass_fa.py` | 纯 AscendC 完整稠密 3-Q 连续流水 FlashAttention（无稀疏，动态读取 `aicCoreNum`，直出 BSND；PV 累加融合混合精度 `AscendC::Axpy(acc_fp32, pin_fp16, 1.0)` 替代 `Cast+Add`，保留精确 FP32 `Div`） | 与参考镜像内置官方 `MindIE-SD ascend_laser_attention` 精度完全对齐：`Q/K` 为 **BF16**（×1/256）、`V` 为 **FP16**（×1/256）、`QK^T` 与 `PV` 矩阵乘均为 **FP32 L0C 累加**、在线全局 `max/sum/rescale` 与 `acc` 累加均为 **FP32**、块内 scores/probs/partial 为 **FP16**、最终输出 **BF16**（×256） | 与原版 `35124` 逐比特一致（`max_ulp=0`, `SNR=54.50 dB vs FP32`）；可设 `H3_M12_FA=0` 回退镜像原生 LaserAttention |
| **DiT FC1+SwiGLU & OutProj/FC2 (`R42b`/`R44b`)**<br>`plugin/m9_fc1.cpp`, `plugin/m9_queue.cpp`, `plugin/catlass_fc1.py`, `plugin/tp_overlap.py`, `plugin/block_chain.py` | **纯 BF16 N-Band 片上融合 2-Accumulator Strassen-Winograd `FC1+SwiGLU`**（按 `aicCoreNum` 动态选 `<2,6>` 适配 20-AIC / `<2,3>` 适配 24-AIC，严格图内 `floor(len/256)*128` 切分，零跨请求混合；尾行与预热走零解包 `fc1_tail_swiglu_nz`；在线权重/激活预处理经 `ev_start` 同步在 `out_proj` 旁路流重叠）；Out/FC2 走 CATLASS 纯 AIC NZ GEMM | 纯 **BF16 输入/中间值**、**FP32 L0C 矩阵乘累加**、**FP32 Winograd 线性重组**、**FP32 SwiGLU**、BF16 输出（**零量化**、零逐行动态缩放，代数精确 $C = AB$ 双线性恒等式） | `img1×100×` 验证 `img0/img2` **0-bit 跨请求绝对隔离**；20-AIC `<2,6>` 与 `<2,4>` 逐位一致（`max_ulp=0`）并再快 `-18.4 ms/img`；设 `H3_STRASSEN_FC1=0` 回退标准 CATLASS `m9_fc1` |
| **DiT TP2 通信与残差门控 (`M34d`)**<br>`plugin/ascendc_ops.cpp`, `plugin/ascendc_queue.cpp`, `plugin/tp_overlap.py` | 零拷贝 Direct Peer-HBM（`SIO=1`）+ CANN 硬件跨 Die Notify（`OpCommand::RunOpApi`）+ 融合 `H3GateP2P5376`（动态读取 `aiv()` 适配 40/48 AIV） | BF16 局部与对端读取、**FP32 跨卡求和 + FP32 残差门控 + FP32 RMSNorm + FP32 AdaLN 调制**、BF16 输出 | 双卡 `torch.equal=True`（`0-ULP`） |
| **Qwen3-VL 文本编码加速 (`R39b`/`R42b`/`R44b`)**<br>`plugin/text_fusion.py`, `plugin/dual_die.py`, `H3PeerAddBF16` | 同波次纯文本因果批处理 + Fused QKV/SwiGLU + 复用 `PeerHBMContext` SIO 缓冲区与硬件 Notify + **设备常驻 `rotary_inv_freq` 与 50 层因果分桶共享内存池 `torch.npu.NPUGraph`**（首次预热去噪结束后、预热 HTTP 返回前，以请求无关的纯全零 `[3, S, 5120]` BF16 张量与 `0..S-1` 位置预捕获 `S∈{128,256,384,512}` 四个桶并共用 `graph_pool_handle()`，正式请求 0 录图、严格不读取提示词/种子/请求特征） | BF16 线性投影、**FP32 累加**、**FP32 跨卡求和**、**FP32 RoPE 逆频率**、BF16 输出 | 双卡四桶 B3/B2 对比按需图与 Eager `max_ulp=0`；正式计时录图数 `0`；设 `H3_TEXT_GRAPH=0` 回退 Eager |
| **4K VAE 并行解码与静态图 (`R37b`/`R40`/`R42b`)**<br>`plugin/vae_fusion.py`, `plugin/vae_split.py`, `plugin/image_wave.py` | 双 Die 图像级并行（`B=2` 零 Tile 通信、`B=3` 减 67% Tile 通信）+ 24 块 `npu_rms_norm`/`npu_swiglu` 融合 + 单一静态 `batch=32` `torch.npu.NPUGraph`（含偶数尾批 `28→32` 对齐入图与 BF16 autocast / 流回退守卫） | 沿用官方 **BF16 AMP**、**FP32 RMSNorm**、**FP32 RoPE 频率** | 16/16 4K 图像 RGB 逐字节一致（`0-diff`） |
| **并发合批与噪声并行 (`R37b`)**<br>`plugin/image_wave.py`, `plugin/direct_png.py` | TP2 同尺寸请求合批（最大 `H3_WAVE=3`，每请求独立注意力边界）+ Rank 0 后台线程生成 CPU 种子噪声并与 Qwen3-VL 重叠 | 每条请求独立 `torch.Generator(device='cpu').manual_seed(seed)`、FP32 噪声 | 双卡 `0-ULP` 一致 |
| **启动期 NFS 预取与并行冷编译 (`R38`)**<br>`plugin/nfs_prefetch.py`, `launch.py` | 仅在 NFS/Lustre 且可用内存不足以整包缓存时启用双卡奇偶分片滑动窗口顺序预取（`POSIX_FADV_SEQUENTIAL` + 消费后 `DONTNEED` 控内存）；按 CPU 核数并发编译 4 个离线 C++/AscendC `.so` | 仅加速权重文件读取与内核编译，不改变任何权重数据或推理计算 | 151+ 单元与冷启动联测通过 |
| **无损 PNG 编码与服务后处理 (`M28`/`R39b`)**<br>`plugin/pack_rgb.c`, `plugin/direct_png.py`, `plugin/fast_json.py`, `plugin/shm_ring.py` | 预缺页 `/dev/shm` 通信环 + L1 融合 NEON 无损 Stored PNG & Base64 直写预分配槽 + 零扫描 ASGI 响应 + 单/双核受限 Pod 异步后处理非阻塞错峰（多核自动关闭） | 严格无损 PNG（Filter 0 + zlib stored + `libdeflate` Adler32/CRC32，固定 `50,339,652 B`） | 与标准无损 PNG + Base64 逐字节完全一致 |

### 3. 环境变量配置说明（默认通过 `start.sh` / `launch.py` 生效）

| 环境变量 | 默认值 | 允许取值 | 用途与生效范围 |
| :--- | :---: | :---: | :--- |
| `H3_WAVE` | TP2=`3`（单卡=`1`） | `1..5` | TP2 同尺寸文生图最大合批数；单请求/编辑任务自动走原生单图路径 |
| `H3_WAVE_WAIT_MS` | `250` | `0..500` | 合批等待上限（ms）；仅 `H3_WAVE>=2` 生效 |
| `H3_SMART_WAIT` / `H3_FULL_WAIT` | `1` / `1` | `0, 1` | 满批 3 请求立即放行，满批后紧随 2 请求免等待立即入队 |
| `H3_M12_FA` / `H3_M12_MODE` | `1` / `35124` | `0, 1` / `35124` | 启用纯 AscendC 稠密 3-Q FlashAttention；设 `0` 回退镜像 LaserAttention |
| `H3_CATLASS_QKV_PACK` / `H3_CATLASS_FC1_SWIGLU` / `H3_CATLASS_OUT_FC2` / `H3_STRASSEN_FC1` / `H3_STRASSEN_QKV` | 全 `1` | `0, 1` | 启用 DiT 全部 200 层 CATLASS BF16/FP32-accum 融合算子与纯 BF16 N-Band Strassen-Winograd `FC1+SwiGLU` / `QKV+Pack`（设 `H3_STRASSEN_FC1=0` 或 `H3_STRASSEN_QKV=0` 分别回退标准 CATLASS 算子） |
| `H3_PEER_HBM` / `H3_PEER_HBM_SIO` / `H3_ASCENDC_GATE_P2P` | `1` / `1` / `1` | `0, 1` | 启用 DiT 零拷贝 Direct Peer-HBM（SIO）+ 硬件跨 Die Notify + 融合门控 |
| `H3_PAIR_TEXT` / `H3_TEXT_FUSION` / `H3_TEXT_PEER_HBM` / `H3_TEXT_ATTN_NZ` / `H3_TEXT_GRAPH` | 全 `1` | `0, 1` | 启用 Qwen3-VL 因果批处理、算子融合、直连 Peer-HBM AllReduce、Attention NZ 与 50 层因果分桶静态 `NPUGraph` |
| `H3_ASYNC_RANDN` / `H3_WAVE_NOISE` | `1` / `1` | `0, 1` | 启用 Rank 0 后台线程 CPU 种子噪声生成与文本编码重叠 |
| `H3_VAE_IMG_PAR` / `H3_VAE_FUSION` / `H3_VAE_FULL_BATCH` / `H3_VAE_GRAPH` | `1` / `1` / `1` / `1` | `0, 1` | 启用 4K VAE 图像级双卡并行、算子融合与静态 `batch=32` `NPUGraph` |
| `H3_DIRECT_PNG` / `H3_STORED_PNG` / `H3_FAST_JSON` / `H3_ASYNC_POSTPROC` / `H3_SHM_RING` | 全 `1` | `0, 1` | 启用 L1 融合 NEON 无损 PNG+Base64、零扫描 ASGI 响应与 `/dev/shm` 预缺页环 |
| `H3_POSTPROC_PACE_MS` | `1200` | `>= 0` | 仅在 `<=2` CPU 核受限 Pod 上启用，非阻塞错峰避免波次交界 CPU 抢占；多核 Pod 及末波自动为 `0` |
| `H3_NFS_PREFETCH` | `auto` | `auto, force, 0` | 仅在 NFS/Lustre 且可用内存不足整包缓存时启用双卡滑动窗口顺序预取；本地盘自动零开销旁路 |

### 4. 最新主线验证记录

- **R44b 主线最新双场认证（开发机 `Ascend910_9382`，单核 `taskset -c 0`，纯 `bash start.sh`，并发 5）**：
  - **Standard `1+15`（`6a1fbb`）**：正式 15 图总耗时 **`168.688 s`（`11.246 s/img`）**，较 `R42b`（`169.88 s`）再快 `-1.19 s`，较 64.36 分 `R40`（`173.05 s`）快 **`-4.37 s`**；`CAPTURES warmup 8 formal 0`（正式请求零录图），启动 HBM `62,617 MiB`（零增长），正式 HBM `57,341 MiB`（较 R42b 反降 `687 MiB`），`zh4k-002 PSNR = 24.63 dB`（`macro64 = 29.84 dB, cos = 0.9954`），`LEFTOVER=[]`。
  - **15-Distinct 全异提示词 `1+15`（`9cb906`）**：正式 15 图总耗时 **`167.884 s`（`11.192 s/img`，Wave 6 达 `9.721 s/img`）**，较 64.36 分 `R40`（`172.851 s`）快 **`-4.97 s` / `-331 ms/img`**；`16/16` 唯一无损 `50,339,652 B` 健康 PNG，`zh4k-001 = 19.31 dB`（高于 R42b `18.95 dB`），`zh4k-002 = 24.63 dB`；全量回归 **`174 passed, 0 skipped`**。
  - **20-AIC 官方核数芯片加速叠加**：在 `R42b` 的 `M12 FA Axpy`（`-115 ms/img`）与 `Strassen FC1`（`-172 ms/img`）基础上，新增 `M35d Strassen QKV`（20-AIC 单项 `-107.8 ms/img`）、`FC1 <2,6>`（`-18.4 ms/img`, `0-ULP`）及 `Qwen3-VL` 四桶共享池预热零张量预录图（彻底消除正式计时录图与 CPU0 抢占）。
- **官方评测平台实测（`71cb16b` / R40）**：**作品得分 `64.360268 分`**，正式 15 图总耗时 `213.84 s`（`14.256 s/img`，吞吐 `4.208 张/分钟`，`0` 错误），平均 **`CLIPScore = 0.393734`**（达标）。
- **历史 R42b 认证基线（`e5e733f`）**：Standard `169.879 s`（`11.325 s/img`）、15-Distinct `168.657 s`（`11.244 s/img`）。

---

## 历史演进记录（v0.2 – v0.8）

以下保留早期 `v0.2` 至 `v0.8` 的详细实验脉络以供溯源。[单图权重放置实验](experiments/v08/README.md) 对比主机文本层数和显存占用。[v0.7 Attention 与 DiT 实验](experiments/v07/README.md)记录算子计时、完整出图和数值验证。历史对照见 [v0.6 通信与融合](experiments/v06/README.md)、[10 层双缓冲](experiments/prefetch/README.md) 和 [v0.4 并发实验](experiments/README.md)。

本方案早期阶段参考了 Ascend/model-agent 公开竞赛 PR 的调度思路（BSD-3-Clause，独立实现，未复制源码或使用其成绩）：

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

1. **加载与内存分配**。启动器依据 PyTorch 可见的逻辑 NPU 数量和调度器掩码选择并行度，不扩大设备可见范围。关闭多线程权重加载，减少分片同时驻留造成的内存峰值。使用 eager 执行和可扩展内存段。实际占用取决于容器配额和权重布局。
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
| `experiments/` | v0.4 至 v0.8 公开样例实验、复现命令及测试状态 |

可选的 `benchmark.output`、Model Agent 调优截图、社区贡献 PR 报告本版未附。

## 技术参考

- [Ascend-SACT 的 MiniMax-H3-Image-NPU 文生图调用示例](https://ai.gitcode.com/Ascend-SACT/MiniMax-H3-Image-NPU) 使用权重路径作为模型名。这里使用评测镜像已有的实现，未套用其针对另一版本的补丁。

- [vLLM-Omni 初始模型支持](https://github.com/vllm-project/vllm-omni/pull/10120) 和 [昇腾部署配置](https://github.com/vllm-project/vllm-omni/blob/486ea32b732b278f2d1e0784021185932c34f2e3/recipes/MiniMaxAI/MiniMax-H3-Image-NPU.md) 提供了原生 pipeline、TP 和逐层卸载配置。
- [MindIE-SD 的 H3-Image 昇腾指南](https://github.com/Ascend/MindIE-SD/blob/dev/examples/minimax-h3-image/infer.md) 提供了权重布局和 A3 环境参考。
- [同赛题公开部署记录](https://gitcode.com/be_pinnacle1/minimax-h3-image-vllmomini) 提示了低内存下的权重加载风险。本实现只分层放置部分文本编码器参数，独立实现拼图优化，未采用其他项目的评测结果。
