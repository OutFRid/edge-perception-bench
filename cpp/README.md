# cpp/ — C++ 版端到端推理流水线

> 本目录是 `edge-perception-bench` 的**性能工程延伸**：把现有 Python 流水线
> （`scripts/r14_e2e_stream.py`、`scripts/r2_dms_pipeline.py`、`scripts/r13_latency_v2.py`）
> 用 C++17 重写一遍，用于验证「同一件事两种实现、逐位一致、C++ 版 E2E 更快」。

## 为什么放在本仓库而不是独立仓

C++ 版与 Python 版共用同一块板、同一批 OM、同一套测量口径，
**逐位一致性验证必须就地完成**；单独开仓会让「两种实现对照」这条叙事断掉。

## 目录

```
cpp/
├── CMakeLists.txt
├── include/epb/
│   ├── acl_error.hpp       # ACL 错误码包装 + EPB_ACL_CHECK 宏
│   ├── device_buffer.hpp   # device 内存 RAII（move-only / 析构 noexcept）
│   └── ring_queue.hpp      # 容量固定、满时覆盖最旧的 SPSC 环形队列
├── src/
│   └── device_buffer.cpp
├── tests/
│   ├── test_main.cpp       # smoke：错误码保留 + 覆盖式语义
│   └── test_ring_queue.cpp # SPSC 并发压测（配 TSan）
└── tools/
    └── bench_e2e.cpp       # 占位，待 W4/W8/W9 实现
```

## 构建

**无 ACL 环境（本地 / WSL，用于跑 sanitizer 闭环）**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CMake 会打印 `ACL not found -> EPB_HAS_ACL=0`，`DeviceBuffer` 走降级分支
（构造直接抛 `AclError`），其余逻辑可正常编译与测试。

**板端（有 CANN）**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DEPB_ACL_ROOT=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Sanitizer

```bash
# 数据竞争
cmake -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DEPB_SANITIZE=thread
cmake --build build-tsan -j && ctest --test-dir build-tsan --output-on-failure

# 内存错误 + 未定义行为
cmake -B build-asan -DCMAKE_BUILD_TYPE=Debug -DEPB_SANITIZE=address
cmake --build build-asan -j && ctest --test-dir build-asan --output-on-failure
```

`test_ring_queue` 的不变量是 `consumed + dropped == kFrames`——
覆盖式语义下每帧要么被消费、要么被丢弃，用来同时验证并发安全与语义正确。

## 口径约定（与 Python 版对照时必须遵守）

| 项 | 约定 |
|---|---|
| 延时 | 三种口径不可混用：bench 纯推理 / msprof device / 流水线 E2E。跨实现对比**必须固定在同一口径内** |
| 帧队列 | 覆盖式丢弃语义对齐 `r14_e2e_stream.py`（容量 1，供帧不阻塞，丢帧由消费端统计） |
| 统计 | p50/p95/p99 分列；尾部只报区间，不报单点 |
| 一致性 | 预处理 / 后处理输出与 Python 版逐位比对（`max_abs_diff = 0` 或浮点求值顺序差异 < 1e-6） |

## 路线（W1–W12）

| 周 | 内容 |
|---|---|
| W1 | 工具链、警告级别、sanitizer 闭环 |
| W2 | RAII 封装 `DeviceBuffer` / `Stream` / `Context` / `Model` |
| W3 | 读 `acl_rt.cpp` + `acl.cpp`，定位 finalize 与 context 生命周期 |
| W4 | 单帧推理跑通，与 Python 版逐位一致 |
| W5 | `RingQueue` 扩 MPMC + TSan 压测 |
| W6 | `BufferPool`（预分配、每帧 malloc 次数归零） |
| W7 | `ThreadPool`（future/promise、优雅停机） |
| W8 | 1/2/4 路流水线装配，吞吐/丢帧曲线与 Python 版同口径对照 |
| W9 | `Stats`：p50/p95/p99 + Bootstrap CI，与 `r12_bootstrap_ci.json` 交叉验证 |
| W10 | 读 `memory.cpp` 或 `stream.cpp`，解释 R12 内存双口径结论 |
| W11 | 性能剖析，消除热路径拷贝，C++ vs Python E2E 对比 |
| W12 | 收口：README、构建脚本、一致性验证报告 |

## 约束

- **不复制 `cann-runtime-src` 的任何代码**。该仓库有 pre-commit 强制许可证头校验，
  只读其源码理解机制，实现必须自己写。
- 提交前确认未引入板端绝对路径、主机名、IP 等环境信息。
- 每周至少一次 commit。
