# 跨平台迁移映射表 · ACL ↔ TensorRT ↔ SNPE

> 对应日历 **R11**（12.13–12.19）：把昇腾上踩出来的「延时/带宽/量化/并发」心智模型，翻译成另外两家边缘栈的通用词汇。
> 目标不是背 API，而是拿到一块新芯片时，**能在 30 分钟内定位「我的六个阶段分别对应它哪个调用、哪把尺子」**。
>
> 上游文档：[`一帧图的旅程-ACL推理数据流.md`](一帧图的旅程-ACL推理数据流.md)（六阶段模型）、[`PTQ量化-精度延时权衡.md`](PTQ量化-精度延时权衡.md)（量化决策流程）、[`DVPP生命周期精读.md`](DVPP生命周期精读.md)（device 侧图像处理）。

## 0. 证据等级标注（诚实边界）

| 标记 | 含义 |
|:---:|---|
| ✅ | **本项目板端实测**（Atlas 200I DK / Ascend310B3 / CANN 7.0.x），数据可在 `results/doc/` 复现 |
| 🔧 | 本项目脚本产出的实测数字，本文引用为「锚点」 |
| 📖 | 官方文档 / 公开实践整理，**本机没有 NVIDIA / 高通硬件，未实测**，迁移前需自证 |
| ❓ | 版本相关或我记忆不确定，列入 §8 待核实清单 |

三家 SDK 版本锚定：CANN 7.0.RC1（板）/ 7.0.1（WSL 编译）、TensorRT 10.x + CUDA 12.x 📖、SNPE 1.6x / QAIRT 2.x 📖。

---

## 1. 一句话心智模型

> **三家都是同一条流水线：编译期把图变成设备指令 → 运行期「整理数据 → 跨总线搬进去 → 排队执行 → 撞栅栏 → 搬回来 → 把数字翻译成人能用的结果」。**
> 概念上没有第四种阶段，差异只在**谁把概念藏起来了**：
> - **ACL**：全摊在 API 表面（malloc / memcpy / execute / synchronize 都得你手写），所以学得最扎实；
> - **TensorRT**：藏在 CUDA stream 和 engine 对象后面（`enqueueV3(stream)` 一个调用里包含拷贝、排队、执行），栅栏变成 `cudaEventSynchronize`；
> - **SNPE**：藏在 runtime 字符串后面（`process()` 直接阻塞返回），**没有显式 stream**，多路靠并发实例数 + performance policy。

**推论**：在 ACL 上建立的「H2D/D2H 是延时大户、Host CPU 才是大头、量化收益是硬件属性」这三条，是**流水线结构属性**，换平台照样成立；变的只是「用哪把尺子量」。

---

## 2. 三层结构总览

| 层 | 干什么 | 昇腾 CANN / ACL ✅ | NVIDIA TensorRT 📖 | 高通 SNPE 📖 |
|---|---|---|---|---|
| **编译期** | 图 → 设备指令 + 权重布局 | ONNX →（ATC）→ **`.om`** | ONNX →（Builder/nvonnxparser）→ **`.plan`**（serialized engine） | ONNX/TF →（`snpe-onnx-to-dlc`）→ **`.dlc`**（→ QNN **context binary `.bin`**） |
| | 谁决定算子融合 | ATC + 固件算子库（310B 有硬限制墙） | `BuilderFlag` + kernel 自动调优 + **Timing Cache** | converter + HTP 图准备（`snpe-dlc-graph-prepare`） |
| **加载期** | 建立会话 / 拿到 I/O 元数据 | `aclInit`→`aclrtSetDevice`→`aclrtCreateContext/Stream`→`aclmdlLoadFromFile`(**mid**)→`aclmdlCreateDesc`(**desc** 读 shape/size) | `cuInit`/context → `nvinfer1::IRuntime::deserializeCudaEngine` → `createExecutionContext` → `getTensorShape/getNbIOTensors` | `Snpe::createInstanceFromFile(..., runtime="htp")` → `setup()` → `getInputTensorNames/getOutputDimensions` |
| **执行期** | 六个阶段 + 栅栏 | `aclrtMalloc`/`Memcpy`/`aclmdlExecute(Async)`/`aclrtSynchronizeStream` | `cudaMallocAsync`/`cudaMemcpyAsync`/`enqueueV3(stream)`/`cudaStreamSynchronize` | `Snpe::process(inputMap, outputMap)`（内部同步）/ `getExecuteStats` |

### 2.1 六阶段逐个落位（本项目心智模型 × 三家）

| 阶段 | 昇腾 ACL ✅ | TensorRT 📖 | SNPE 📖 |
|---|---|---|---|
| ① 解码 | OpenCV `imread` / **DVPP JPEGD**（`acldvppJpegDecodeAsync`） | CPU libjpeg / **`nvJPEG`**（GPU）/ Jetson **NVDEC** | CPU / **Promo** 色彩转换 / Android `MediaCodec`+NV12 直入 |
| ② 预处理 letterbox | Host `cv2.resize+copyMakeBorder` ✅ 或 device `acldvppVpcResize/CropAndPaste` ✅ | CUDA kernel / **DALI** / Jetson **VIC(VPI)** / DeepStream `nvstreammux`+`nvvideoresize` | **SNPE Promo**（scale/pad/dither，CPU 或 GPU）；量化 DLC 要求输入已按 encoding 归一 |
| ③ H2D | `aclrtMalloc(DEVICE)` + `aclrtMemcpy(H2D)` | `cudaMemcpyAsync(H2D)`；pinned host (`cudaMallocHost`) 才快；零拷贝可 UVA | 默认 `Snpe_DataMap` 走 host 拷贝；零拷贝用 **shared buffer / dmabuf**（`SNPE_ALLOCATION_TYPE_SHARED`） |
| ④ 推理 | `aclmdlExecute` / `aclmdlExecuteAsync` | `IExecutionContext::enqueueV3(stream)` | `Snpe::process()` / `execute()` |
| ⑤ 栅栏 + D2H | `aclrtSynchronizeStream` → `aclrtMemcpy(D2H)` | `cudaStreamSynchronize` / `cudaEventSynchronize` → `cudaMemcpyAsync(D2H)` | 无显式栅栏：`process()` 返回即完成；异步自己包线程 |
| ⑥ 后处理 NMS/逆映射 | Host numpy + `cv2.dnn.NMSBoxes` ✅ 同左 | 同左（可搬 GPU：`BatchedNMSPlugin` / TRT 内置 DetectionOutput） | 同左（CPU；或写 **UDO** 自定义算子塞进图里在 HTP 跑） |

> **不变量**：②⑥ 永远在 CPU 侧（除非你主动把 NMS/预处理做成插件/UDO 算子）。本项目 🔧 实测 `preprocess+postprocess = 51.8ms` ≫ NPU 侧 `23.2ms`，**这条结构差在三家都成立**，也是换平台后第一件事（先量 Host，再怪 NPU）。

---

## 3. 性能分析工具与指标对照（R11 主菜）

### 3.1 尺子对照表（按「要量什么」组织，而非按工具）

| 要量的东西 | 昇腾 ✅ | TensorRT 📖 | SNPE 📖 |
|---|---|---|---|
| **端到端吞吐** | 自写 bench + `msprof` | `trtexec --iterations=200 --avgRuns=100 [--noDataTransfers --useCudaGraph]` | `snpe-throughput-net-run --duration=60 --concurrency=N --runtime=htp` |
| **单帧分段延时** | 自写 wall-clock 分段（本项目 `bench_latency_acl.py` 🔧） | `cudaEventRecord/ElapsedTime` 夹每段；或 `nsys` 时间线 | `Snpe::getExecuteStats(SNPE_STATS_INFERENCE_MICROSECONDS)` ❓枚举名 + 自己夹 host 段 |
| **逐层/逐算子耗时** | **`msprof --ai-core=on`** → `*_op_statistic.json`，MindStudio 时间线 | `trtexec --dumpProfile --exportLayerInfo`；`IProfiler::reportLayerTime`；`IEngineInspector`（层名/精度/输出）；重 kernel 用 **Nsight Compute** | `snpe-net-run --debug`（dump 每层输出 + 时间线，❓输出文件名版本相关）；QNN 链路用 `qnn-profile-viewer` 读 profiling JSON |
| **调用栈 / CPU 侧瓶颈** | `perf` / `py-spy`（Host 段） | `nsys profile`（GPU+CPU 同轴，找 launch gap 与 memcpy） | `simpleperf` / Android Studio Profiler（HTP 侧看不到，只有总时长） |
| **带宽 / bound 类型判定** | msprof device 管道分类：**mac/vec（算力） vs mte1/mte2/mte3/fixpipe（搬运）** 🔧 | ncu 的 `DRAM Throughput %` / `SM %` / `Achieved Occupancy`；roofline 判 memory-bound | HTP 侧无直接暴露 ❓ → 只能靠 **对比 w8a8 / fp16 / 换 backend（gpu↔htp）延时差** 反推 |
| **显存/内存峰值** | `msprof --memory-usage` / `npu-smi info -t mem` 🔧（1681→1688 MiB，单路增量 ~7MiB） | `cudaMemGetInfo` 前后差；`trtexec --memPoolSize`；`nvidia-smi` | 无统一工具 ❓；Android 侧看 `dumpsys meminfo <proc>` + 自己统计 shared buffer 池 |
| **利用率 / 功耗 / 频率** | `npu-smi info`（AICore %、温度、功耗、编解码路数） | `nvidia-smi dmon`；Jetson：`tegrastats` / `jtop`，且**必须先 `nvpmodel` + `jetson_clocks` 锁频** | `snpe-platform-validator`（backend 可用性）；功耗 ❓（Trepn 已停更，多用 adb + sysfs） |

**记忆法**：`msprof` ≈ `nsys`（时间线）+ `ncu`（算子内），而 SNPE 只有「总时长 + 层 dump」两件套，**HTP 是三家中最黑盒的**。所以在昇腾上练出的分段计时纪律，到高通上不是可选项而是唯一选项。

### 3.2 概念层对照：bound 判定怎么换语言

本项目 R4 的结论「310B 上 yolov8n 是**访存/搬运 bound**（mte+fixpipe 5.66ms > mac+vec 3.54ms）」🔧，换平台的说法：

| 昇腾术语 ✅ | NVIDIA 对应 📖 | 高通对应 📖 | 通用含义 |
|---|---|---|---|
| AI Core（mac/Cube） | Tensor Core / SM | HTP 的 Hexagon MXU | 矩阵乘算力单元 |
| Vector Core（vec） | CUDA core（FP32/FP16 pipe） | Hexagon V66+ HVX | 逐元素/激活函数 |
| MTE1 / MTE2 / MTE3 | global→shared load、DRAM read、L2→SMEM 各段 | HTP 的 TCMA（直接内存访问） | 数据搬运引擎 |
| fixpipe | 输出写回 / 布局转换 | — | 写回通路 |
| L1 Buffer / Unified Buffer | Shared Memory（SMEM）/ Register File | VTCM（Hexagon Tensor Memory） | 片上暂存 |
| 算子切分/融合失败回退 CPU | kernel 缺失回退 `IPluginV2`/CPU fallback | 算子不支持则 DLC 转换**直接报错**（不是回退，是拒绝） | 「图能不能整张跑在 NPU 上」 |

> ⚠ 行为差异（**最影响 debug 节奏**）：昇腾 ATC 遇不支持算子会警告并塞 CPU 回退；高通 converter 遇不支持算子在转换期就失败退出；TensorRT 会 fallback 到非融合 kernel 或报 plugin 缺失。**同一张 ONNX 在三家的「编不过 / 跑不快」表现形式完全不同。**

### 3.3 同步语义对照（本项目最大认知坑的三家版本）

| 问题 | 昇腾 ✅ | TensorRT 📖 | SNPE 📖 |
|---|---|---|---|
| 提交任务是异步吗 | `aclmdlExecuteAsync` 是；`aclmdlExecute` 内部已同步 | `enqueueV3` 永远异步（入 stream 队列） | `process()` 同步阻塞 |
| 栅栏在哪 | `aclrtSynchronizeStream(stream)` | `cudaStreamSynchronize` / `cudaEventSynchronize` | 不需要（返回即完成） |
| 忘记栅栏的后果 | 拷回上一帧或全 0 🔧（R1 踩过） | 读到未写完的 buffer | 无此坑（代价是没法手动 overlap） |
| 想 H2D/计算/D2H 三段重叠 | 多 stream + 双缓冲 | 多 stream + **CUDA Graphs** 消 launch 开销 | 多实例并发 + `--concurrency` |
| 计时该夹哪段 | 必须显式夹 load/prepare/h2d/execute/sync/d2h（本项目 `bench_latency_acl` 🔧） | `trtexec --noDataTransfers` 才是「纯推理」口径；带拷贝才是 E2E | 只有推理总时长，前后处理自己夹 |

> **可迁移的方法论**：无论哪家，报出第一个数字前必须先回答「**我的计时窗口覆盖了 §2.1 的哪几个阶段**」。本项目「推理 27ms」≠「端到端 144ms」的教训 🔧，在三家都会重演。

---

## 4. 量化链路对照（R5/R6/R8 的坑换平台还疼吗）

| 维度 | 昇腾 AMCT/modelslim ✅ | TensorRT 📖 | SNPE 📖 |
|---|---|---|---|
| 官方 PTQ 工具 | **AMCT 0.11.1**（`calibration`→`deploy_model.onnx`）/ 新版 **modelslim** | **隐式**：`IInt8EntropyCalibrator2` 喂数据；**显式**：直接吃 QDQ ONNX（ModelOpt/ORT 产） | **量化优先设计**：`snpe-dlc-graph-quantize --input-list`，产 QT8/QT16 + encoding 文件 |
| **能否吃标准 QDQ ONNX** | ❌ **ATC 直接拒绝**（`No parser is registered for Op`，板端 7.0.RC1 与 WSL 7.0.1 双实测 🔧） | ✅ 原生支持（这是 TRT 最省事的地方） | ⚠ 需转换期保留 encoding；标准 QDQ 一般走 QNN/`snpe-dlc-graph-quantize` 重新标定，不是直接接受 |
| 标定方法 | MinMax / **Percentile(99.99)** / **IFMR 迭代**（AMCT 独有，本项目精度达标的关键 🔧） | MinMax / Entropy(2) / (Legacy)Calibrator；`algorithm` 可多选并行搜 | 内置（可 `--use-encodings-from-file` 复用外部 encoding，PPQ 等第三方即走此路） |
| 权重粒度 | per-channel / per-tensor | per-channel（较新版本 Conv 默认） | per-channel（`--权重量化选项`，❓ 具体 flag 名待核实） |
| 混合精度 | **fp16 权重 + int8 激活** 受限；v3~v7 五版修复图全被 310B 硬件墙阻断 🔧 | `PrecisionConstraint` 逐层锁 dtype，最灵活 | 仅激活 16bit（w8a16）可选 |
| 收益本质 | **硬件属性**：CPU(ORT) 上 INT8 反而慢 1.3×，上板才快 ↓20.6% 🔧 | 同样硬件属性：无 Tensor Core 的老卡 INT8 无收益 | HTP 有 int8 MAC → 收益显著；GPU backend 走 fp16 更划算 |
| 精度评估口径 | 三层：**cosine / conf / 检出数+IoU**（R6 铁律：cosine 0.998 也能藏住检出=0 🔧） | 同（mAP/框 IoU 必测，别只看张量误差） | 同（自写脚本读 `snpe-net-run` 输出 raw，套本项目 `r8_board_eval` 口径） |

**本节最该带走的一条**：本项目「ATC 拒 QDQ → 被迫用 AMCT/IFMR → 多花一整周（R5→R8）」🔧 的教训，**根因是「工具链假设未先验证」，不是昇腾独有毒药**。换任何平台，第一步都是拿**一个** QDQ 模型走通「转换→上板→复测」全链，再排量化对比的工期。

---

## 5. 反向走表：本项目 6 条实测结论，换平台是否成立

| # | 本项目结论（锚点数据 🔧） | 是否硬件无关 | 在 TensorRT 上怎么验 | 在 SNPE 上怎么验 |
|:-:|---|:---:|---|---|
| 1 | **Host CPU 是单帧延时大头**：pre 21.88 + post 29.88 ms ≫ NPU 侧 23.2 ms（E2E 144ms，含 render 61.5ms） | ✅ 结构无关 | 同 §2.1 分段夹表；若 render 关掉、走 DeepStream 零拷贝，E2E 会大幅塌缩 | `process()` 只报推理，前后处理必须自己夹；结论只会更极端 |
| 2 | **INT8 收益是硬件属性**：CPU/ORT −1.3×，板端 +20.6%（16.07→12.76/13.89ms） | ✅ 取决于有无 int8 MAC | `trtexec --fp16` vs `--int8` vs `--best`，同一 engine 对比；Jetson 上锁频再测 | `snpe-throughput-net-run --runtime=htp`（QT8） vs `--runtime=gpu:fp16` |
| 3 | **量化必须精度-速度成对呈现**：modelslim 78.4fps 但 IoU=0；AMCT 72.0fps / IoU 0.973 才是甜点 | ✅ 纯方法论 | 同一批 16 帧，对 FP32 算框 IoU（别只信 cosine） | `snpe-net-run` 出 raw 张量，复用本项目 `r8_board_eval` 的口径 |
| 4 | **device 侧访存/搬运 bound**（5.66 > 3.54ms）→ I/O 减半才有收益 | ⚠ 需各自工具证 | ncu 看 `DRAM Throughput %`；或 `--noDataTransfers` 与含拷贝差值 | ❓ 无直接口径，靠换 backend/换 batch 的延时差反推 |
| 5 | **DVPP 替 OpenCV 无净收益**（8.11 vs 7.55ms，Host 源 BGR 帧被 H2D/D2H 往返 2.63ms 吃掉）；收益边界是「数据已在 device」 | ✅ 结构无关（同 §1 推论） | 同理：JPEG 直接 `nvJPEG`→device 上做 resize/normalize，才省得掉拷贝；Jetson 用 V4L2+VIC 零拷贝 | 用 **Promo 对 NV12 输入** + shared buffer，让帧从 camera/MediaCodec 直接进 device 域 |
| 6 | **多路甜区 2~4 路**：聚合 64→88fps 见顶，8 路退化 −21%、p95 251ms | ⚠ 单 die 算力有限时成立 | `trtexec` 单实例看饱和点；多路用多 context 或多进程；GPU 上 batch 维往往比多流更划算 | `snpe-throughput-net-run --concurrency=1/2/4/8`（几乎是为这个问题量身定的工具） |

> 表里 ⚠/❓ 的行就是「不能直接搬、必须重测」的行。**结论可迁移，数字绝不可迁移。**

---

## 6. 术语速查（三语词典）

| 通用概念 | 昇腾说法 ✅ | NVIDIA 说法 📖 | 高通说法 📖 |
|---|---|---|---|
| 编译好的模型工件 | OM 文件（`.om`） | Engine / plan 文件（`.plan`） | DLC（`.dlc`）/ QNN context binary |
| 编译器 | **ATC** | TensorRT Builder（+ `nvonnxparser`） | `snpe-onnx-to-dlc` / `qnn-onnx-converter` |
| 运行时句柄 | `model_id`（mid）+ `desc` | `ICudaEngine` / `IExecutionContext` | `Snpe` 实例 / `DlContext` |
| 执行队列 | Stream（`aclrtStream`） | CUDA Stream | 无（靠并发实例） |
| 设备内存 | Device 显存（`aclrtMalloc`） | Device Memory（`cudaMalloc*`） | HTP/DSP 可见内存（shared buffer） |
| 片上图像加速单元 | **DVPP**（VPC / JPEGD / JPEGE / VICLR） | Jetson **VIC** + **NVDEC/NVENC** + `nvJPEG` | **Promo** + C2D/Venus |
| 定点化模型 | INT8 OM（AMCT/modelslim 产） | INT8/FP16/BF16/FP8 engine | QT8 / QT16 DLC |
| 标定数据集清单 | `--input_data_type` + 标定 bin 列表 | `IInt8Calibrator` 迭代器 | `--input-list`（每行 raw 路径） |
| 自定义算子 | 新增/适配 GE Op | `IPluginV2/V3` | **UDO**（User Defined Ops） |
| 逐层分析产物 | `msprof` 的 `op_statistics.json` | `--dumpProfile` / nsys `.nsys-rep` | `--debug` dump / QNN profile json |
| 设备健康自检 | `npu-smi info` / `acl_diag` | `nvidia-smi` / `deviceQuery` | `snpe-platform-validator` |
| 性能档位 | 频率/功耗封顶设置 | `nvpmodel` + `jetson_clocks` | `SNPE_PERFORMANCE_POLICY_*` |

---

## 7. 迁移 checklist（拿到新芯片的前 8 步）

1. **先确认 backend 可用**：`npu-smi info` / `nvidia-smi -L`（Jetson 加 `jetson_clocks` 锁频）/ `snpe-platform-validator --runtime htp`。
2. **锁频 / 固定功耗档位**，否则延时曲线全是噪声（Jetson `nvpmodel`、高通 performance policy、昇腾 `npu-smi -s`）。
3. **跑通官方最小样例**（昇腾 pyACL bench / `trtexec --onnx=` / `snpe-net-run`），拿到第一个纯推理数字。
4. **补分段计时**：把 §2.1 六阶段各自夹表，明确报出的数字覆盖哪几段。
5. **验证工具链假设**：一个 QDQ INT8 模型走完「转换 → 上板 → 复测」，不通就立刻改路线（昇腾教训 R5→R8）。
6. **逐层 profiling 定 bound**：算力 bound 还是搬运 bound，决定后面优化是砍层还是砍 I/O。
7. **并发饱和点**：1/2/4/8 路扫一遍，记录聚合吞吐 + 单路 p95（p95 比均值更能暴露退化）。
8. **对照本表回填**：把该平台真正用到的名字，写进 §3/§4 表格的空列，形成第二版。

---

## 8. 待核实清单（不在本机瞎猜，后续有硬件再补）

| 项 | 不确定点 | 核实方式 |
|---|---|---|
| SNPE 逐层耗时输出 | `snpe-net-run --debug` 在不同版本产出的文件名/格式（layer timing vs 仅 tensor dump）不一致 | 装 QAIRT 后跑 canned 例子；或走 QNN + `qnn-profile-viewer` |
| SNPE HTP 带宽/占用指标 | 是否暴露类似 mte/DRAM% 的口径 | HTP 侧目前认知为黑盒，需实测确认 |
| SNPE per-channel 量化 flag | `snpe-dlc-graph-quantize` 具体选项名 | 以所用版本 `--help` 为准 |
| TensorRT 逐层口径 | 10.x 起 `--dumpProfile` 输出格式与 `IEngineInspector` 的 JSON 字段 | TRT 10 文档 + 实跑 |
| 昇腾 vs TRT 的 DLA/二级算力单元 | 310B 是否有等价「独立低延时小核」可类比 Jetson DLA | 待查 310B 资料（本项目暂按无处理） |
| 零拷贝跨栈细节 | ACL 侧 DMA-BUF/CMA 与高通 shared buffer、Jetson `NvBufSurface` 是否同一抽象层级 | 后续做多路媒体流水线时实测 |

> 本节存在的原因：**没有 NVIDIA / 高通实机，任何标 📖 的行都只是「文档级映射」，不能当性能结论用。** 日历里 R12 的定稿引用本文时，应保留 📖/❓ 标记。

---

## 9. 脱稿自测七问（讲不出的就是盲区）

1. 六阶段流水线在 ACL / TensorRT / SNPE 上各自的「栅栏」在哪？哪家根本没有栅栏，为什么？
2. 为什么 `trtexec` 的默认数字不能直接和我们的 16.07ms 比？要加哪个参数才对等？
3. 三家对「标准 QDQ ONNX」的态度分别是什么？我们被哪家坑过、坑在哪一步？
4. 昇腾 msprof 里的 mac / vec / mte / fixpipe，在 NVIDIA 侧分别叫什么？判 bound 的通用问法是什么？
5. 「Host CPU 才是大头」这条结论，为什么在 SNPE 上只会更严重？（提示：`process()` 的返回语义）
6. DVPP 在 Host 源 BGR 帧下无净收益的边界条件是什么？搬到 Jetson/高通上对应哪条路径才算「数据已在 device」？
7. 换平台后哪 4 个数字必须重测、绝不能沿用昇腾的？（提示：延时、吞吐饱和点、量化收益、带宽占比）

---

## 附：官方文档索引

- 昇腾 CANN / ACL：`https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/`（ATC 命令、pyACL API、msprof 工具）
- 昇腾 msprof / MindStudio 性能分析：`https://www.hiascend.com/software/mindstudio`
- TensorRT 开发指南 + `trtexec`：`https://docs.nvidia.com/deeplearning/tensorrt/`（Developer Guide → Performance Profiling / Quantization）
- Jetson 多媒体与 VPI（VIC 用法）：`https://docs.nvidia.com/jetson/archives/` 、`https://developer.nvidia.com/vpi`
- SNPE / QAIRT（原 Snapdragon Neural Processing Engine）：`https://docs.qualcomm.com/doc/80-63442-10/topic/SNPE_general_tools.html`（工具清单）、QNN 后端为后续主线
- 本项目对照实现：`scripts/infer_yolo_acl.py`、`scripts/bench_latency_acl.py`、`scripts/r7_multi_stream.py`、`scripts/r9_make_charts.py`
