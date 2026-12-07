# HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU

把若干「停车点静止采集」的 ROS 2 bag，转换成**候选点云地图**的完整流水线：
单站导入 → 站间配准 → 位姿图联合优化 → 跨站支持/原始射线校验融合 → GNSS 地理关联 →（可选）GNSS 联合位姿优化并重新融合为 ENU 地图。

> 本仓库为源码版：不含编译产物、虚拟环境与原始数据。首次运行前请按第 5 节完成一次环境安装；GPU 后端还需在本机重新编译运行库。

---

## 目录

1. [这是什么](#1-这是什么)
2. [处理流程](#2-处理流程)
3. [仓库结构](#3-仓库结构)
4. [环境要求](#4-环境要求)
5. [安装与首次部署](#5-安装与首次部署)
6. [输入数据要求](#6-输入数据要求)
7. [快速开始](#7-快速开始)
8. [主要参数](#8-主要参数)
9. [输出与成功判据](#9-输出与成功判据)
10. [其他运行方式](#10-其他运行方式)
11. [自动修复机制](#11-自动修复机制)
12. [CPU / GPU 后端](#12-cpu--gpu-后端)
13. [已知限制与声明](#13-已知限制与声明)
14. [文档索引](#14-文档索引)
15. [仓库与许可](#15-仓库与许可)

---

## 1. 这是什么

| 项 | 说明 |
|---|---|
| 输入 | 多个停车点的 ROS 2 bag（`sensor_msgs/PointCloud2`，默认 `/rslidar_points`；地理关联需要 RTK 话题） |
| 中间产物 | 每站几何点云 PCD、五帧原始可见性证据、站间相对位姿、位姿图 |
| 输出 | `archive_map.pcd`、`static_map.pcd`、`ndt_map_0.15m.pcd`；ENU 版地图与坐标说明 |
| 不输出 | 车道线、交通规则、语义高精地图；不输出发布批准或绝对精度证书 |
| 不依赖 | IMU、轮速里程计、车辆运动模型、雷达驱动、RViz、CARLA |

核心思想：**几何点云求位姿，原始五帧核查可见性**。几何点被时间滤波删掉，不等于原始雷达证明该方向没有障碍物，因此两条证据链全程保持分离。

---

## 2. 处理流程

```text
原始 bag（每站静止录制）
        │
        ▼
[1] 导入 import_vehicle_bags.py
    按接收时间选帧 → 5 cm 体素聚合 → 0.5 s 时间窗持久性投票（≥3 窗且 ≥50%）
    → 站 PCD（x/y/z/intensity/observations/temporal_windows）
    → 另存 5 帧未体素化 XYZ 作为 visibility 证据
        │
        ▼
[2] 配准 register_stations.py（耗时间最多的步骤）
    粗云 0.40 m / 细云 0.15 m；FGR + RANSAC + height-yaw 多提议
    → 两轮 GICP（对应距离 1.20 m / 0.40 m）
    → 互逆一致性、法向可观性、五帧射线一致性筛选
    → joint_hypotheses.solve_joint 全图多解搜索
    → pose_graph_optimizer.optimize 稀疏鲁棒优化
    → 两阶段原始帧有限面片复核
    → station_poses.csv
        │
        ▼
[3] 融合 fuse_station_map.py
    0.12 m 支持半径、30° 法向、5 cm spread
    → 2 个 session / 2 个物理站 / ≥1 m 基线
    → 候选冲突经五帧射线穿透反证（5 选 3、两个独立观察站）
    → archive / static / ndt 三种抽稀输出
        │
        ▼
[4] GNSS 地理关联 gnss_georeference.py
    RTK 固定解锚点 + 实测杆臂 → 局部地图到 ENU 的刚体变换
        │
        ▼
[5] GNSS 联合优化（可选）build_gnss_joint_map.py
    GNSS 位置因子 + LiDAR 几何边联合求解 → 重新融合 ENU 点云
```

任一阶段失败都会保留失败报告并停止后续阶段。

---

## 3. 仓库结构

```text
tools/stop_go/            主流程：导入、配准、位姿图、可见性、融合、验收、恢复
tools/stop_go/tests/      可移植回归测试与独立参考夹具
tools/hdmap_common/       PCD 读写与位姿公共工具
apps/gnss_live/           RViz 实时显示天线位置与轨迹
apps/auto_station_recovery/  失败站自动诊断与恢复监督器
scripts/                  一键建图、增量、图恢复、可移植安装与 GPU 编译
scripts/portable/         run_fresh.sh / build_gpu.py / install_runtime.py 等
config/                   选圈名单、GNSS 标定、缓存与图升级兼容策略
docs/                     全部说明文档（迁移、流程、GNSS、增量、恢复、运行步骤）
vendor/gpu/               GPU 重建所需第三方源码、补丁与许可证
source_snapshot.json      226 个固定源码/运行库的 SHA-256 基线
PORTABLE_MANIFEST.json    交付包逐文件清单
requirements-humble.txt   Python 依赖版本
```

---

## 4. 环境要求

| 项 | 要求 |
|---|---|
| 系统 | Ubuntu 22.04 x86_64 |
| ROS | ROS 2 Humble（`/opt/ros/humble/setup.bash` 必须存在） |
| Python | 3.10，项目内 `.venv`（`--system-site-packages`） |
| 数值库 | numpy 1.21.5、scipy 1.8.0、open3d 0.20.0、PyYAML 6.0.2、threadpoolctl |
| rosbag | `rosbag2_storage_mcap`、`rosbag2_storage_default_plugins` |
| GPU（可选） | NVIDIA 驱动 + CUDA 12.8、GCC/G++ 11、CMake ≥ 3.22；实测 RTX 4000 Ada（sm_89） |
| 内存 | 建议 ≥ 32 GB；站数越多融合阶段峰值越高 |

---

## 5. 安装与首次部署

```bash
cd <仓库根目录>

# 1) Python 依赖（CPU 用户也可先装 cpu）
bash scripts/portable/install_dependencies.sh --backend gpu

# 2) GPU 运行库编译与安装（仅 GPU 后端；需要 vendor/gpu 完整）
.venv/bin/python scripts/portable/build_gpu.py --jobs 2 --cuda-arch auto
.venv/bin/python scripts/portable/install_runtime.py --receipt build/portable/gpu_build.json

# 3) 环境检查
.venv/bin/python scripts/portable/check_environment.py --backend gpu
```

### 5.1 取回 GPU 第三方源码（本仓库不含）

本仓库为源码版，`vendor/gpu/` 只保留元数据、补丁与许可证，不含两份大源码树：`cccl-2.2.0/`（约 113 MB）与 `cupoch_source/`（约 122 MB）。只有编译 GPU 运行库时才需要它们；CPU 后端可跳过本节。

版本与校验值见 `vendor/gpu/SOURCE_PROVENANCE.json`：

| 组件 | 上游地址 | 版本 / 标识 |
|---|---|---|
| CCCL | https://github.com/NVIDIA/cccl | tag `v2.2.0`，归档 SHA-256 `e27678a9d583f9994e591367e864425e722050a9ee1d721b2bd736b442b768d4` |
| Cupoch | https://github.com/neka-nat/cupoch | commit `17a8f13e9355e7634a8155b211f8ba1dd53dfefc` |

```bash
cd <仓库根目录>

# 1) CCCL 2.2.0
curl -L -o /tmp/cccl_v2.2.0.tar.gz \
  https://github.com/NVIDIA/cccl/archive/refs/tags/v2.2.0.tar.gz
sha256sum /tmp/cccl_v2.2.0.tar.gz   # 应为 e27678a9d583f9994e591367e864425e722050a9ee1d721b2bd736b442b768d4
tar -xzf /tmp/cccl_v2.2.0.tar.gz -C vendor/gpu     # 解出 cccl-2.2.0/
cp /tmp/cccl_v2.2.0.tar.gz vendor/gpu/

# 2) Cupoch 固定提交 + 7 个已启用子模块
git clone https://github.com/neka-nat/cupoch /tmp/cupoch
git -C /tmp/cupoch checkout 17a8f13e9355e7634a8155b211f8ba1dd53dfefc
git -C /tmp/cupoch submodule update --init \
  third_party/dlpack third_party/imgui third_party/libSGM third_party/pybind11 \
  third_party/spdlog third_party/stdgpu third_party/tinyobjloader
mv /tmp/cupoch vendor/gpu/cupoch_source
```

`vendor/gpu/patches/` 的两个补丁（`minimal_eigenvalue_fix.patch`、`cuda_12_8_build_compatibility.patch`）**已应用**在基线源码里，按上面步骤取回的树需要自行应用；构建器不会重复打补丁。

注意事项：

- **上游原始树不等于基线树。** 基线副本已剔除 Git 元数据、3 个 CMake 生成头文件（`cupoch_source/src/cupoch/cupoch_config.h`、`visualization/shader/shader.h`、`third_party/libSGM/include/libsgm_config.h`）、Windows 预编译库（`imgui/**/glfw*.lib`、`tinyobjloader/tools/windows/premake5.exe`），并把 10 处符号链接展开为普通文件。完整清单见 `SOURCE_PROVENANCE.json` 的 `excluded` 与 `materialized_symlinks`。
- `build_gpu.py` 编译前会用 `vendor/gpu/SOURCE_MANIFEST.json`（16706 个文件）核对**文件集合**与**逐文件 SHA-256**，没有跳过开关；重建树与基线不一致会直接拒绝构建。
- 若需要逐字节复现原基线，最省事的方式是取得包含完整 `vendor/gpu/` 的交付包（Git LFS 或发布附件），而不是手工从上游拼装。确认要使用自建树时，只能重新生成 `SOURCE_MANIFEST.json`，并接受 vendor 绑定不再是原基线。
- `build_gpu.py` 编译前会强校验 `vendor/gpu/` 文件集合与 `SOURCE_MANIFEST.json` 完全一致；**不要裁剪已取回的 vendor 文件**。
- 它会同时调用 `verify_bundle.py`，因此 3 个 `.so` 必须已存在。源码仓库建议用 Git LFS 保存这三个文件（约 61 MB），详见 `docs/仓库上传_运行步骤与数据格式.md`。
- `install_runtime.py` 会替换三个 `.so` 并刷新 `source_snapshot.json` / `PORTABLE_MANIFEST.json` 的绑定。

---

## 6. 输入数据要求

```text
<DATA_ROOT>/
├── run01/
│   ├── S000_20261116_105204/     # 一个 bag 目录 = 一个停车点
│   │   ├── metadata.yaml
│   │   └── S000_20261116_105204_0.mcap
│   └── ...
└── run05_rtk/
```

关键约束：

1. 每个 bag 目录必须有非空 `metadata.yaml`，且所有 `.mcap` / `.db3` 都被它索引；存储类型仅 `mcap` 或 `sqlite3`。
2. 点云话题默认 `/rslidar_points`，必填 `x/y/z`，并要求扩展字段 `ring:UINT16`、`timestamp:FLOAT64`、`feature:UINT8`。
3. 每站静止录制约 10–12 s；程序不补偿车体运动，不做点时间去畸变。
4. 至少 2 个 session、2 个物理站；融合需要 ≥1 m 观测基线。
5. 地理关联需要 RTK：`/gnss/fix`（NavSatFix）、`/gnss/quality`（JSON 字符串）、`/gnss/nmea_raw`（GGA）。

完整字段、GNSS 质量门槛与选圈 JSON 格式见 [`docs/仓库上传_运行步骤与数据格式.md`](docs/仓库上传_运行步骤与数据格式.md)。

---

## 7. 快速开始

### 7.1 只读预检（不创建输出）

```bash
PROJECT=$(pwd)
DATA_ROOT=/绝对路径/原始数据根目录
OUT=/绝对路径/结果目录/fresh_$(date +%Y%m%d_%H%M%S)

bash "$PROJECT/scripts/portable/run_fresh.sh" \
  --backend gpu --data-root "$DATA_ROOT" --output "$OUT" \
  --use-recorded-gnss --check
```

### 7.2 正式运行（后台）

```bash
mkdir -p "$(dirname "$OUT")"
nohup bash "$PROJECT/scripts/portable/run_fresh.sh" \
  --backend gpu --data-root "$DATA_ROOT" --output "$OUT" \
  --use-recorded-gnss > "${OUT}.log" 2>&1 &
```

- `--output` 必须不存在，且不要在项目目录或数据目录内。
- 选圈默认读 `config/migration_runs.json`，也可用 `--runs run01 run05_rtk` 临时覆盖。
- 沿用原数据标定用 `--use-recorded-gnss`；新安装/新数据必须用 `--gnss-config`。
- 默认导入 4 进程；CPU 配准最多 16 进程；GPU 配准 1 进程 + 2 个粗配准进程。
- 可选 `--gnss-weight-policy geometry-backoff` 启用按几何门槛的权重回退。

### 7.3 查看进度

```bash
tail -f "${OUT}.log"
tail -f "$OUT/geometry/logs/import.log"
python3 -c "import json;d=json.load(open('$OUT/geometry/build_report.json'));print(d['status'],d['stage'])"
```

---

## 8. 主要参数

| 阶段 | 默认值 |
|---|---|
| 导入 | 5 cm 体素；1.5–100 m；0.5 s 窗口；≥3 窗且 ≥50%；首尾不裁剪 |
| 配准采样 | 粗 0.40 m / 细 0.15 m |
| 配准对应 | 粗 1.20 m / 细 0.40 m |
| 配对门槛 | 双向 fitness ≥0.35、RMSE ≤0.25 m、互逆 ≤0.10 m / 0.50° |
| 配准模式 | `joint` + `height-yaw`；16 workers（CPU）；cache 80；模型预算 4096 |
| 原始帧复核 | `ray-consistency` + `visibility-source=raw-frames` |
| 融合支持 | 半径 0.12 m、法向 30°、spread 5 cm |
| 冲突候选 | 半径 0.30 m、全局上限 5% |
| 融合门槛 | ≥2 session、≥2 物理站、基线 1 m、每站覆盖 ≥20%、静态点 ≥500 |
| 输出抽稀 | archive 0.05 m / static 0.10 m / NDT 0.15 m |

参数由 `scripts/portable/run_fresh.py` 与 `scripts/build_all_runs.sh` 组合确定；修改阈值属于算法变更，需要重新评估验收。

---

## 9. 输出与成功判据

```text
$OUT/
├── launch.json                 本次选择、环境、标定摘要、总体状态
├── geometry/
│   ├── build_report.json
│   ├── stations/               站云 PCD、五帧证据、import_report.json
│   ├── registration/           station_poses.csv、registration_edges.csv、报告
│   └── maps/                   archive / static / ndt 点云
└── gnss_joint_enu/
    ├── build_report.json
    ├── gnss_joint_state.json
    └── stages/                 ENU 重融合地图与 map_coordinate_info.yaml
```

成功需同时满足：

1. `launch.json` 的 `status == "complete"`；
2. `gnss_joint_enu/build_report.json` 的 `stage == "complete"` 且 `status == "georeferenced_candidate_map_complete"`；
3. 进程正常退出，报告中的文件路径真实存在。

---

## 10. 其他运行方式

| 场景 | 入口 | 文档 |
|---|---|---|
| 从原始 bag 全新建图 + GNSS 联合 | `scripts/portable/run_fresh.sh` | [运行步骤](docs/仓库上传_运行步骤与数据格式.md) |
| 只要几何地图与地理关联 | `scripts/build_all_runs.sh` | [建图命令](docs/BUILD_ALL_RUNS_GNSS.md) |
| 复用旧站追加新圈 | `scripts/build_incremental_map.sh` | [增量建图](docs/INCREMENTAL_BUILD.md) |
| 图求解失败后受控恢复 | `scripts/build_graph_recovery.sh` | [图恢复](docs/GRAPH_RECOVERY.md) |
| 配准中断后复用已测点对 | `tools/stop_go/resume_registration_checkpoint.py` | [当前命令速查](docs/CURRENT_RUN_COMMANDS.md) |
| 排除异常站后复用其余测量 | `tools/stop_go/prepare_cache_migration.py` | [缓存迁移](docs/CACHE_MIGRATION.md) |
| 已完成地图仅重算地理关联 | `tools/stop_go/finish_vehicle_georeference.py` | [当前命令速查](docs/CURRENT_RUN_COMMANDS.md) |
| 已完成地图做 GNSS 联合优化 | `scripts/build_gnss_joint_map.sh` | [GNSS 联合 ENU](docs/GNSS_JOINT_ENU.md) |
| 实时显示天线位置 | `apps/gnss_live/start.sh` | [当前命令速查](docs/CURRENT_RUN_COMMANDS.md) |

---

## 11. 自动修复机制

默认开启，可通过环境变量或 CLI 关闭：

- **导入阶段**：仅当时间滤波保留不足 10% 体素时，才检查完整原始帧序列；要求双向近邻、水平/垂直稳定结构均通过，且至少 5 个独立时间窗口，才采用有证据的静态前缀。原始 bag 不修改，几何与五帧证据始终使用同一区间。
- **配准阶段**：识别候选连接不足的局部单位，在可信连接附近与相邻站之间做有限搜索；每次至少 96 个 height-yaw 候选，最多 2 轮、总计 64 对。新结果逐对保存，仍须通过原配准门槛、全图共识、原始帧可见性与融合检查。
- **不会**删站、强行连接或降低阈值来“凑成功”。
- 开关：`AUTO_CONNECTIVITY=0`、`AUTO_STATIONARY_CROP=0`；预算：`AUTO_CONNECTIVITY_MAX_PAIRS`（1–256）、`AUTO_CONNECTIVITY_ROUNDS`（1–4）。
- 审计：`views[].automatic_stationary_selection`、`import_report.json`、`registration/auto_connectivity.json`。

---

## 12. CPU / GPU 后端

| 后端 | 配准进程 | 说明 |
|---|---|---|
| `cpu` | 16（可下调） | 默认后端，无需 CUDA |
| `gpu` | 1 + 2 粗配准 | GICP、精配准法向、验收近邻、射线查询走 GPU；FPFH、图优化、融合仍用 CPU |

- GPU 必须 `REGISTRATION_WORKERS=1`；CPU 必须 `COARSE_WORKERS=0`。
- GPU 环境检查失败不会自动回退 CPU，需显式 `--backend cpu`。
- 运行库绑定在 `source_snapshot.json` 中，换机器后必须重新编译安装。

---

## 13. 已知限制与声明

- 地图原点为第一站 LiDAR 坐标系；ENU 地图原点固定为标定配置中的参考点，Z 为相对切平面的 Up 分量。
- 依赖「停车点静止采集」，站与站之间的行驶过程没有观测；不补足缺失轨迹，也不推断车头朝向。
- 位姿图残差、融合覆盖率、射线未反驳都只是**内部一致性**，不等于绝对精度或在线定位验收。
- `release_approved` 默认 `false`，`independent_validation` 默认 `not_run`；发布前必须另做独立静态/动态验收。
- 源码文件被 `source_snapshot.json` 固定（226 项）。修改 `tools/stop_go/`、`scripts/` 等固定文件会导致启动校验失败。

---

## 14. 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/仓库上传_运行步骤与数据格式.md`](docs/仓库上传_运行步骤与数据格式.md) | 安装、数据格式、运行、产物判据、停止恢复、仓库打包 |
| [`docs/建图流程与函数调用详解.md`](docs/建图流程与函数调用详解.md) | 逐阶段函数级说明（最详细的算法文档） |
| [`docs/MIGRATION_HUMBLE.md`](docs/MIGRATION_HUMBLE.md) | 迁移到 Ubuntu 22.04 / Humble 的完整步骤 |
| [`docs/BUILD_ALL_RUNS_GNSS.md`](docs/BUILD_ALL_RUNS_GNSS.md) | 选圈、后台启动与 GNSS 命令 |
| [`docs/GNSS_JOINT_ENU.md`](docs/GNSS_JOINT_ENU.md) | GNSS 联合优化、ENU 坐标定义与验证范围 |
| [`docs/INCREMENTAL_BUILD.md`](docs/INCREMENTAL_BUILD.md) | 增量建图与 `--resume` 约束 |
| [`docs/GRAPH_RECOVERY.md`](docs/GRAPH_RECOVERY.md) | 图求解失败后的受控恢复 |
| [`docs/CACHE_MIGRATION.md`](docs/CACHE_MIGRATION.md) | 删站迁移与缓存复用 |
| [`docs/CURRENT_RUN_COMMANDS.md`](docs/CURRENT_RUN_COMMANDS.md) | 各类运行方式命令速查 |
| [`docs/CAPTURE_SEGMENTS.md`](docs/CAPTURE_SEGMENTS.md) | 补采断点与跨段检索 |
| [`docs/AUTO_STATION_RECOVERY.md`](docs/AUTO_STATION_RECOVERY.md) | 失败站自动诊断与恢复 |
| [`docs/GPU_BACKENDS.md`](docs/GPU_BACKENDS.md) | GPU 后端能力、验证与限制 |
| [`docs/REGISTRATION_OPTIMIZATION.md`](docs/REGISTRATION_OPTIMIZATION.md) | 配准优化历程与结论 |
| [`docs/PERFORMANCE_UPDATE.md`](docs/PERFORMANCE_UPDATE.md) | 性能与线程控制实测 |
| [`docs/DEPENDENCIES_HUMBLE.md`](docs/DEPENDENCIES_HUMBLE.md) | 依赖来源与安装说明 |
| [`docs/REPO_CODE_INVENTORY.md`](docs/REPO_CODE_INVENTORY.md) | 仓库代码逐文件清单 |
| [`docs/测试迁移说明.md`](docs/测试迁移说明.md) | 测试迁移与运行方式 |

---

## 15. 仓库与许可

- 本仓库只包含源码、配置、文档，以及 `vendor/gpu/` 的元数据、补丁与许可证；不含 `build/`、`.venv/`、`.so`、结果目录与原始 bag，也不含两份第三方 GPU 源码树（取回方法见 [5.1](#51-取回-gpu-第三方源码本仓库不含)）。
- `vendor/gpu/` 入库部分约 4 MB，包含 `README.md`、`SOURCE_PROVENANCE.json`、`SOURCE_MANIFEST.json`（16706 个文件的 SHA-256 基线）、`patches/` 与 `licenses/`；两份源码树 `cccl-2.2.0/`（113 MB）与 `cupoch_source/`（122 MB）需按 5.1 自行取回。
- 三个 GPU `.so`（约 61 MB）不入库；可用 Git LFS 或发布附件分发，否则新机器必须按第 5 节重新编译生成。
- 第三方组件许可证见 `vendor/gpu/licenses/` 与 `runtime/cupoch_patched/licenses/`。
- 本项目代码的对外许可尚未声明；对外分发前请补充许可证文件。

---

### 变更摘要（历史）

- 2026-12-04：补齐其他电脑迁移入口 `scripts/portable/`，支持自定义数据目录、显式 CPU/GPU、实测 GNSS 配置，并串联 GNSS 联合 ENU。
- 2026-11-27：GNSS 联合优化新增 `--gnss-weight-policy geometry-backoff`，按 `w、w/2、w/4、w/8` 有界重解，只用几何边门槛选权重。
- 2026-11-27：新增已完成地图的 GNSS 联合位姿优化入口 `scripts/build_gnss_joint_map.sh`。
- 2026-11-24：新增 run06_rtk 增量入口，复用旧站与精确候选缓存。
- 2026-11-22：同步实采验证通过的 CPU/GPU 流水线与线程控制优化。
