---
hardware: NPU
tags:
  - NPU
---

# MiniMax-H3-Image 昇腾 A3 文生图推理优化

[昇腾平台模型适配调优挑战赛 · 文本生成图片专题](https://competitions.atomgit.com/competition/2128344276733841409/publish)

**候选分支 `release/candidate-r55`**，面向一张 A3、两个逻辑 die、各 64 GiB HBM。[单图权重放置实验](experiments/v08/README.md) 对比主机文本层数和显存占用。[v0.7 Attention 与 DiT 实验](experiments/v07/README.md)记录算子计时、完整出图和数值验证。尚未测本版正式成绩。历史对照见 [v0.6 通信与融合](experiments/v06/README.md)、[10 层双缓冲](experiments/prefetch/README.md) 和 [v0.4 并发实验](experiments/README.md)。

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

### R55 双 die 默认路径与复核（规则 II.1–II.4，#279 第 7 项）

1. **权重与精度**。使用官方权重。BF16 象限与 NZ 布局均可逐位还原，矩阵乘使用 BF16/FP16 输入和 FP32 累加，保留原模型的 FP32 投影。无量化或有损权重。浮点运算顺序变化可能影响舍入。
2. **完整计算与隔离**。每图执行 6 步、全部 50 层及所有有效 token 的稠密注意力。沿用 R52 的逐图半区边界与尾行处理，不剪枝、不跳步、不跨请求复用特征或结果。
3. **R55b 通信与核数**。`tp_overlap.py` 的双图 PeerHBM 默认分块参数为 OUT 16、FC2 14。QKV、M25、FA 调度及向量核预算通过 `get_device_limit()` 限定可用核数，查询失败时采用硬件核数。FA 原生发射与共享工作区仍按硬件上限分配。侧流在主流事件后写入，主流等待完成事件再复用缓冲区。
4. **M50b/M51 投影**。`m9_fc1.cpp` 的 FC1_APRE 融合分支使用 `MmadAtlasA2Preload<true>`。M25 仅在 FC2（K=7168）且可用 AIC 不超过 20 时预取并按分块交替遍历 N 方向（蛇形 L2 访问）。其余 FC2 及所有 OUT（K=3584）使用 Pingpong。
5. **M49 解码与构建**。在 20/24 AIC 上，VAE OUT 可直接读取连续 BNSD 注意力输出，NZ 格式的 QKV、W1 和 W2 按核数选择分块。`plugin/vae_build.sh` 优先调用 `$root/aarch64-linux/bin/bisheng`，该文件不可执行时从 PATH 查找编译器。启动器编译五个扩展，推理进程只加载。
6. **图捕获与后处理**。预热时用全零输入捕获 Qwen 四个序列桶和 VAE 32 块解码图，每次重放覆盖输入。`fast_json._workers()` 按 CPU 亲和性及 cgroup 配额选择线程，支持嵌套 cgroup v2。默认三图合批时，1–2、3–5、6–16 个可用 CPU 分别使用 1、2、3 个线程。单线程默认等待窗口 400 ms，多线程为 0 ms，输出无损 PNG。
7. **复现**。服务与客户端分别在同一组 CPU（0 或 0–15）上运行。按上文启动，先预热一张 4K 图片，再以并发 5 发送 15 个不同请求。核对 16 张 PNG、参考图 PSNR、分阶段 HBM、后处理线程数和等待窗口，以及正式阶段 Qwen 与 VAE 新增捕获数均为零。

### R53 双 die 默认路径（规则 II.1–II.4，#279 第 7 项）

- **M44 输入与输出**。默认启用 `H3_STEP_FAST=1`。`plugin/step_fast.py` 保持 `video_patch_proj` 每步使用严格 FP32 输入和投影，写入 BF16 嵌入时才转换。打包图像逐步执行文本细化，校验文本和图像行区间互不重叠且在界内，只对填充间隙写零。`plugin/block_chain.py` 通过 `ascendc_queue.cpp` 调用 `ascendc_ops.cpp` 的 AIV_ONLY 内核 `H3BoundaryNorm`，融合首层 AdaLN 的归一化与调制。末层将门控残差、最终 RMSNorm 与调制合并，保留 BF16 舍入边界，再将 FP32 输出交给原有 PDD 投影。形状、索引或输出头不匹配时保留原路径。
- **M45d 解码**。`plugin/vae_ascendc.py` 默认启用 `H3_VAE_OUT_RESSCALE=1` 和 `H3_VAE_W2_RESSCALE=1`。`vae_fusion.py` 无损重排 OUT、W2 的 BF16 权重为可逆 NZ 布局，偏置扩展为 FP32。`vae_queue.cpp` 在当前流提交 `vae_fused_gemm.cpp` 的 `H3VaeProjResScale`。各行列块并行投影，配对向量核完成模型自带的逐通道残差乘加，乘积与和分别按 BF16 舍入。双缓冲槽通过跨核标志同步后复用。`vae_ops.cpp` 的 `H3VaeRmsOnly` 以 FP32 归约，按需为相邻子层计算 RMSNorm。
- **精度与隔离**。保留原模型指定的 FP32 投影，稠密主干使用 BF16/FP16 和 FP32 累加。每图完整执行 6 步、全部层与有效 token，不量化、不做二次幂或逐行缩放、不稀疏化、不跨请求缓存。沿用全零输入预热捕获和每次重放前覆盖输入的流程，正式阶段要求 Qwen 和 VAE 捕获数均为零。核数由设备查询和运行时限额决定，按 `GetBlockNum()` 分工，不写死 AIC/AIV 数。通过 `tests/test_m44_dit_misc.py` 复核逐图扰动、填充和精度，通过 `tests/test_m45_vae_w2_resscale.py` 检查 NZ 权重逐位还原。

### R52 双 die 默认路径（规则 II.1–II.4，#279 第 7 项）

- **M38c 逐图处理尾行**。在 R51 的增量 `strassen_prep`、`ws_a_fc2` 和 20 AIC 双图/三图 QKV `(1,6)` 调度上，`plugin/catlass_fc1.py` 与 `plugin/catlass_qkv.py` 向队列传入每张图的真实行数 (n)。新版 FC1 半区按 `ceil(n/32) × 16` 对齐，QKV 半区精确取 `ceil(n/2)`。`m9_fc1.cpp`、`r24_qkv.cpp` 在每张图内限定上、下半区的读取和写回。奇数行或不满块时缺失的配对行按零处理，所有有效行均参与计算。支持的 4K Strassen 路径省去单独的 `fc1_tail` 和 QKV `mode=2` 尾块发射及每层合计约 269 MB 的权重重读。无准备状态的首层 QKV 仍用 `mode=3`。下文 R51 的半区向下取整公式仅适用于旧版队列。
- **M42/M42f 解码**。默认 `H3_VAE_W1_SWIGLU=1`、`H3_VAE_QKV_PACK_FUSED=1`。`plugin/vae_w1_swiglu.cpp` 的 `H3VaeW1SwiGLU` 融合 W1 投影与 SwiGLU，`plugin/vae_fused_gemm.cpp` 的 `H3VaeQkvPackFused` 融合 QKV 投影、Q/K 归一化、RoPE 和输出排布。两者使用 CATLASS `MIX_AIC_1_2`，`vae_ops.cpp` 合并向量访存。`vae_ascendc.py` 对这三个源文件、`vae_queue.cpp` 和 `vae_build.sh` 计算 SHA-256 缓存键，启动时由 `launch.py` 构建并加载 `_h3_vae_ext.so`。设备和运行时限额共同决定发射核数，使用 `GetCoreNumAic()`、设备 AIV 查询和 `GetBlockNum()`，不固定 20/24 AIC 或 40/48 AIV。
- **精度与复核**。新投影使用 BF16 输入及权重、FP32 累加。NZ 权重重排可逆，`tests/test_m42_vae_w1_swiglu.py` 对 W1 和 QKV 逆变换逐位检查（0 ULP），该结论仅针对布局。`tests/test_m38_zero_tail_reload.py` 检查奇数行、尾部补零及扰动单图后的其他图逐位一致性。全程保留稠密注意力、6 步、全部层和有效 token，不量化，不做二次幂或逐行缩放，不做跨请求缓存。延续 R51 的全零输入 NPUGraph 预热，正式阶段要求 Qwen 和 VAE 新捕获数均为零。核对日志中的 `W1+SwiGLU active` 和 `QKV+Pack active`。

### R51 双 die 交付路径与复核（规则 II.1–II.4）

1. **计算与权重**。在下述 R44b 基础上保留每图完整 6 步、50 层、全部有效 token 和稠密注意力。矩阵乘用 BF16/FP16 输入、FP32 累加。QKV、FC1 的 BF16 象限打包与 VAE 的 NZ 转换仅重排权重，逆变换可逐位恢复。Strassen 的临时和差仅在计算时形成，运算次序和 BF16 舍入可能改变输出。不量化、不保存有损权重、不引入动态或二次幂缩放，不复用跨请求特征。
2. **M36g/h/i 注意力**。默认 `H3_M12_FA=1`、`H3_M12_MODE=35124`。`plugin/qk_matmul_m12.hpp` 用 UnitFlag 同步 QK 的 MMAD 和 Fixpipe。`dit_io.py`、`catlass_fa.py` 校验每图有效长度和填充区，默认 `H3_WAVE=3`，两图或三图在一次发射中各自计算 QK、softmax 和 PV。`m12_fa.cpp` 按图内边界写 BSND 并在核内清零尾部，Q/K 为 BF16，V 和概率为 FP16。单图或批处理条件不满足时仍逐图计算。M36i 额外检验四文档内核的尾部和隔离。队列桥接由 `m12_queue.cpp` 完成。
3. **R47/48/50b 投影与通信**。默认 `H3_CATLASS_QKV_PACK=1`、`H3_CATLASS_FC1_SWIGLU=1`、`H3_CATLASS_OUT_FC2=1`。在 `catlass_qkv.py`、`r24_qkv.cpp` 和 `catlass_fc1.py`、`m9_fc1.cpp` 中，20 AIC 的双图和三图 QKV 使用 `(1,6)`，单图用 `(3,4)`，24 AIC 用 `(2,3)`。逐图配对行数为 `floor(len/256)*128`，尾行完整计算。`H3_WAVE>=4` 时实际超过三图的布局退出三图 Strassen 路径。默认 `H3_P2P_GATE=1`、`H3_ASCENDC_GATE_P2P=1`、`H3_PEER_HBM=1`。`tp_overlap.py` 在每个分块的配对行就绪后增量执行 `strassen_apre`。多图 OUT IMA 在首块门控后准备 FC1 的 `bpre`，FC2 IMB 在首块门控前准备下一层 QKV 的 `bpre`，均使用重叠阶段的 AIV 数。侧流先等待主流开始事件或首块就绪事件，主流在复用工作区前等待完成事件。`block_chain.py` 在第 49 层 FC2 通过 PeerHBM 做 BF16 求和后执行门控。相关设备核与队列桥接见 `ascendc_ops.cpp`、`ascendc_queue.cpp`、`m9_queue.cpp`、`r24_queue.cpp`。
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
