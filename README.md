# edge-perception-bench

> 8TOPS 边缘设备上轻量级感知模型的性能基准测试

## 硬件环境

| 项目 | 详情 |
|------|------|
| 设备 | 华为昇腾 Atlas 200I DK（8 TOPS INT8） |
| 推理框架 | CANN / ONNX Runtime |
| 工具链 | Python 3.x, MindSpore |

## 为什么做这个

车载端侧感知（DMS、环视、舱内行为识别）受限于 5-15 TOPS 的 NPU 预算。
学术界的方法在 A100 上效果惊艳，但没人告诉你它们在 8TOPS 设备上能不能跑、延时多少、功耗多大。

这个仓库回答一件事：
**一个感知模型部署到端侧芯片上，到底花多少时间、占多少内存、精度掉多少。**

## 当前进度

- [x] 昇腾环境部署（CANN 驱动 + ONNX Runtime Ascend）
- [x] DMD 数据集加载 + YOLOv8-nano → OM → **ACL 推理第一帧**（2026-07-20，见 `results/doc/`）
- [x] 修复第一帧人框偏移（2026-10-05，根因为坐标反变换缺失，见 `docs/weekly/` R1 与 `results/image/result_frame0_fixed.jpg`）
- [x] 换模型（MobileNetV3 / YOLOv8s）基准推理 + 逐层 profiling（R3/R4，2026-11-01）
- [x] INT8 量化对比：7 组 PTQ 策略 + 两条 NPU 路线上板 + 混合量化 Pareto（R5–R8/R11）
- [x] 延时 / 功耗 / 精度 可视化（R9/R10/R11，`results/figures/fig1–fig14`）
- [x] **技术报告初稿**：《8TOPS 边缘设备上感知推理的性能瓶颈分析》（R10，2026-12-16）

> 📅 完整周度排期与进度追踪见 **[docs/项目日历.md](docs/项目日历.md)**，每周更新一条周志（`docs/weekly/`）。
> 项目于 2026-07-21 ~ 10-03 因故停摆，2026-10-04 起重新基线推进。

## 基准模型

| 模型 | 输入尺寸 | 参数量 | COCO mAP@0.5:0.95 / @0.5（FP32 板端实测） | 纯推理延时 compute / 合计（FP32→INT8） | 备注 |
|------|----------|--------|-----------------------------------------|-----------------------------------------|------|
| YOLOv8-nano | 640×640 | 3.2M | **36.74 / 51.69**（官方 37.3 / 51.7） | 12.87 → 11.61 ms / 15.09 → 13.68 ms | 检测基线；AMCT INT8 mAP 36.10 |
| YOLOv8-small | 640×640 | 11.2M | 44.16 / 60.54 | 25.43 → 21.91 ms / 28.52 → 25.05 ms | 同架构换规模 |
| MobileNetV3-Small | 224×224 | 2.5M | —（分类模型，无 ImageNet 绝对锚点） | **1.64 → 1.84 ms**（INT8 反而慢 12.3%） | 分类基线；小模型受固定开销支配 |

*数据来源：`results/doc/r13_map_coco.json`、`r14_map_coco.json`、`r14_latency_ext.json`（板端 bench 口径，5 轮×200 iters）。完整测量口径与机制分析见 [docs/技术报告-8TOPS边缘感知推理性能瓶颈分析.md](docs/技术报告-8TOPS边缘感知推理性能瓶颈分析.md)。*

## 环境配置

### DK 网络配置（usb0 静态 IP 192.168.137.2，已持久化）

> 2026-10-05 更新：管理口 IP 已由常驻 systemd watchdog 持久化，**开机 / USB 拔插 / 断电重启后 137.2 会自动回来，不再需要每次手动执行**。根因与方案详见 [docs/DK网络持久化配置.md](docs/DK网络持久化配置.md)。

**Windows 端（一次性）**：开启网络共享，让 PC 成为网关 `192.168.137.1`

```
ncpa.cpl → 右键上网网卡 → 属性 → 共享 → 勾选并选择 USB RNDIS6 适配器
```

**DK 端（一次性安装，之后自动生效）**：把 `scripts/board/` 拷到板子后运行安装脚本

```bash
cd board && sudo bash install-network-fix.sh
# 装完立即生效；重启后由 dk-usb0-fix.service 常驻巡检（每 15s 自愈）保持 137.2
```

<details>
<summary>临时手动应急（未装持久化时，或 watchdog 被停用时）</summary>

```bash
# 执行后 SSH 会断，用 ssh root@192.168.137.2 重连
ip addr del 192.168.0.2/24 dev usb0 2>/dev/null
ip addr add 192.168.137.2/24 dev usb0
ip route replace default via 192.168.137.1 dev usb0
```

</details>

### CANN 环境初始化

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import acl; print('pyACL OK')"
```

## 项目结构

```
edge-perception-bench/
├── README.md
├── docs/
│   ├── 项目日历.md            # 周度排期 + 进度追踪（每周更新）
│   ├── 技术路线.md            # 方法论 + 学习资源索引
│   ├── 技术报告-8TOPS边缘感知推理性能瓶颈分析.md  # 主报告：瓶颈定位 + 量化画像 + 结论修订清单
│   ├── 一帧图的旅程-ACL推理数据流.md   # 六阶段数据流心智模型
│   ├── PTQ量化-精度延时权衡.md      # 量化策略决策规则
│   ├── DVPP生命周期精读.md          # device 侧图像处理与对齐约束
│   ├── 跨平台映射表-ACL-TensorRT-SNPE.md  # 三家边缘栈概念与 profiling 工具对照
│   ├── DK网络持久化配置.md    # usb0 静态 IP 持久化根因与方案
│   └── weekly/                # 每周一条周志
├── scripts/
│   ├── board/                 # 板子侧网络持久化（watchdog + 一键安装）
│   ├── check_env.py           # 环境检测
│   ├── check_env_ascend.py    # 昇腾环境检测
│   ├── acl_diag.py            # ACL 诊断
│   ├── export_yolov8_onnx.py  # 模型导出 ONNX
│   ├── convert_onnx_to_om.sh  # ONNX → OM 离线编译
│   ├── infer_yolo_frame.py    # 单帧推理
│   └── infer_yolo_acl.py      # ACL 端到端推理流水线
├── results/
│   ├── doc/                   # 阶段记录文档
│   ├── image/                 # 推理结果图
│   └── charts/                # 性能图表
└── requirements.txt
```

## 关联文章

本项目的进度日志和设计思路见 [OutFRidBlog](https://github.com/OutFRid/OutFRidBlog)：
- [昇腾 Atlas 200I DK 管理口 IP 持久化：踩坑、根因与常驻 watchdog 方案](https://github.com/OutFRid/OutFRidBlog)（2026-10-05）
- 待发布...

## License

MIT
