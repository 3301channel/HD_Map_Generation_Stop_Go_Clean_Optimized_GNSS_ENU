# 迁移到 Ubuntu 22.04 / ROS 2 Humble，从原始 bag 重新建图

本包面向 **Ubuntu 22.04、ROS 2 Humble、Linux x86_64、Python 3.10**。推荐入口是 `scripts/portable/run_fresh.sh`：显式选择 CPU 或 GPU，读取新机器指定位置的原始 bag，在全新输出目录完成几何建图、地理关联，再进行 GNSS 联合优化并重新融合为 ENU 点云。

迁移不需要旧地图、旧配准结果、旧候选缓存、旧绝对路径或原机器的虚拟环境。GNSS 联合阶段只使用**本次从原始 bag 新算出的**几何结果；它复用本次已验证的配准测量，不重新测量同一批点对。原始 bag、建图项目和结果目录分别存放。

本次交付没有在目标电脑执行依赖安装、GPU 编译、测试或全量建图。旧机器参考环境和历史二进制只能用于追溯；迁移后的可用性应由目标电脑的环境检查和实际运行确认。

## 1. 传输项目与原始数据

传输以下文件到新电脑：

- `HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU_Humble_Source_20261204.tar.gz`
- 同名 `.tar.gz.sha256` 校验文件。
- 需要重建的原始 run 目录。每个 bag 的 `metadata.yaml` 和全部 `.mcap` / `.db3` 分卷必须一起保留；不要只复制某一个数据分卷。

例如，在旧电脑的压缩包所在目录执行以下传输命令，将 `USER`、`NEW_HOST` 和原始数据路径替换成实际值：

```bash
scp HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU_Humble_Source_20261204.tar.gz \
    HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU_Humble_Source_20261204.tar.gz.sha256 \
    USER@NEW_HOST:~/
rsync -a --info=progress2 /path/to/raw-data/ USER@NEW_HOST:~/hdmap-data/
```

在新电脑解压，例如：

```bash
cd "$HOME"
sha256sum -c HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU_Humble_Source_20261204.tar.gz.sha256
tar -xzf HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU_Humble_Source_20261204.tar.gz
PROJECT="$HOME/HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU"
cd "$PROJECT"
```

可用移动硬盘、SCP 或 rsync 传输原始数据。以下路径只是新电脑示例，可换成容量足够的挂载盘：

```text
$HOME/hdmap-data/
├── run01/
├── run01_01/
├── run02/
├── run02_01/
├── run03/
├── run03_01/
├── run04/
├── run05_rtk/
└── run06_rtk/
```

`--data-root` 指向这些 run 目录的共同父目录。run 目录下可保留原有 bag 子目录层次。输入扫描会检查元数据、已索引分卷、重复路径和越界符号链接；发现缺包、空元数据或未索引分卷会停止。不要为了继续运行而创建空 bag 或删除报错记录。

## 2. 安装目标电脑依赖

目标电脑须安装 ROS 2 Humble，并存在 `/opt/ros/humble/setup.bash`。在项目目录执行所选后端的依赖安装：

```bash
cd "$PROJECT"
bash scripts/portable/install_dependencies.sh --backend cpu
```

GPU 用户将上面的 `cpu` 改成 `gpu`。脚本在项目内创建 Python 3.10 的 `.venv`，使用 `--system-site-packages` 访问 Humble 的 Python 消息与 rosbag 库，再安装 `requirements-humble.txt` 固定的数值依赖。迁移包不携带旧 `.venv`，不要把旧 Python 3.12/Jazzy 环境复制过来使用。

CPU 模式不需要 NVIDIA GPU、CUDA 或 Cupoch。GPU 模式还须安装与硬件匹配的 NVIDIA 驱动和 CUDA 12.8 开发工具链，然后在**目标电脑**编译随包提供的 GPU 源码：

```bash
cd "$PROJECT"
nvidia-smi
/usr/local/cuda-12.8/bin/nvcc --version
.venv/bin/python scripts/portable/build_gpu.py --jobs 2 --cuda-arch auto
.venv/bin/python scripts/portable/install_runtime.py --receipt build/portable/gpu_build.json
```

`--cuda-arch auto` 根据目标 GPU 选择架构；CUDA 安装位置不同可加 `--cuda-root /实际/CUDA/目录`。GPU 构建脚本同时提供显式架构和恢复选项，详见其 `--help`。安装步骤根据构建回执替换项目运行库并更新其源码/文件校验绑定。包内原机器的 `.so` 不是跨电脑兼容性保证，建议迁移后先重新编译安装。

GPU 环境检查失败时，入口不会自动改成 CPU。需要改用 CPU 时，明确使用 `--backend cpu`；不要跳过 GPU 检查而继续以 GPU 模式运行。

## 3. 选择数据范围与 GNSS 标定

默认选择来自可编辑的 `config/migration_runs.json`：

```json
{
  "runs": [
    "run01", "run01_01", "run02", "run02_01", "run03",
    "run03_01", "run04", "run05_rtk", "run06_rtk"
  ]
}
```

可编辑该列表，或在命令末尾加 `--runs run01 run05_rtk` 临时覆盖，也可用 `--runs-config /绝对路径/我的选圈.json`。本入口要求非空明确名单；缺失、无效名单及 `"runs": null` 都不会自动扩大为全盘输入。实际名单和 bag 数量会记录到本次 `launch.json`，几何入口还会生成新的输入清单。

`config/gnss_measured.json` 按现有实采数据的已保存配置原样复制，采用 **CGCS2000**，实测杆臂为 **`[-2.046, -0.365, 0.03]` 米**。该向量从 LiDAR 光学原点指向 GNSS 定位天线相位中心，在 **LiDAR 原生 xyz 轴**中表达。它不是任意车辆坐标轴中的偏移量。

仅迁移电脑、重算同一批原始数据时，下面命令中的 `--use-recorded-gnss` 明确选用此配置。**如果重新安装传感器、改变天线位置，或使用其他接收机基准/服务采集新数据，须重新核实并测量。** 将配置复制到单独文件，填写该数据对应的真实基准与杆臂及其确认信息，再用 `--gnss-config /绝对路径/该数据的GNSS配置.json` 替代此开关。入口不会默默把原数据的标定套用到新安装；它要求两种显式选择之一。

仅修改 CGCS2000/WGS84 标签不构成实际基准转换。本项目的 ENU 原点、椭球和高程定义均记录到产物，不会自动生成或批准部署系统所需的投影配置。

## 4. 只检查，不开始建图

先选择三个路径。`OUT` 必须尚不存在，并且不能在项目或原始数据目录内；不要提前创建它。

```bash
PROJECT="$HOME/HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU"
DATA_ROOT="$HOME/hdmap-data"
OUT="$HOME/hdmap-results/fresh_$(date +%Y%m%d_%H%M%S)"
BACKEND=cpu

bash "$PROJECT/scripts/portable/run_fresh.sh" \
  --backend "$BACKEND" --data-root "$DATA_ROOT" --output "$OUT" \
  --use-recorded-gnss --check
```

GPU 用户将 `BACKEND=cpu` 改为 `BACKEND=gpu`。`--check` 依次校验项目文件、环境、GNSS 配置和选定 bag 的元数据，不提取点云、不配准、不融合，不创建输出目录或输入清单。GPU 环境检查会检查所选设备与运行库；它不等于全量数据建图验证。`--help` 可在安装依赖前查看，同样不生成文件。

## 5. 前台运行

检查通过后，使用相同参数去掉 `--check`：

```bash
bash "$PROJECT/scripts/portable/run_fresh.sh" \
  --backend "$BACKEND" --data-root "$DATA_ROOT" --output "$OUT" \
  --use-recorded-gnss
```

如需明确启用项目已有的 GNSS 权重回退，可额外加 `--gnss-weight-policy geometry-backoff`。未指定时保留 `fixed` 默认策略。回退只按原始几何边门槛选择权重，不按检查站结果调权，不会将任何几何或 GNSS 验收上限调大。

默认导入进程数最多 4；CPU 配准进程数最多 16（不超过可见 CPU 数），GPU 配准固定 1 进程并启用 `COARSE_WORKERS=2`。OMP、OpenBLAS、MKL 单进程线程数固定为 1，避免进程嵌套产生大量线程。内存较少时可在命令前设置 `IMPORT_WORKERS=2`，CPU 配准可设置 `REGISTRATION_WORKERS=4`。GPU 必须保持 `REGISTRATION_WORKERS=1`；CPU 必须保持 `COARSE_WORKERS=0`。硬件和数据规模差异较大，本包不承诺统一耗时或内存峰值。

## 6. 后台运行与日志

后台方式使用一个新的结果名称；只提前创建它的父目录，以便把日志放在结果目录旁：

```bash
OUT="$HOME/hdmap-results/fresh_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$(dirname "$OUT")"
nohup bash "$PROJECT/scripts/portable/run_fresh.sh" \
  --backend "$BACKEND" --data-root "$DATA_ROOT" --output "$OUT" \
  --use-recorded-gnss > "${OUT}.log" 2>&1 &
FRESH_PID=$!
printf 'PID: %s\nLog: %s\nOutput: %s\n' "$FRESH_PID" "${OUT}.log" "$OUT"
tail -f "${OUT}.log"
```

退出 `tail -f` 不会停止后台建图。最终状态应查看报告，不能仅根据进程退出、日志中出现地图文件名或某一阶段成功来判断全部完成。

## 7. 阶段顺序、失败行为和产物

```text
新 OUT/
├── launch.json                 本次选择、环境、标定摘要及总体状态
├── geometry/                   原始 bag → 导入 → 配准 → 融合 → 地理关联
│   └── build_report.json
└── gnss_joint_enu/              仅几何和地理关联通过后才启动
    ├── build_report.json
    ├── gnss_joint_state.json
    └── stages/...              联合位姿、重新融合的 ENU PCD、坐标说明
```

第一阶段完整执行 `scripts/build_all_runs.sh`，从本次原始 bag 生成几何地图及地理关联。第二阶段读取**本次** `geometry/build_report.json` 中实际绑定且通过摘要校验的地理关联路径，再使用同一个 `.venv` Python 执行 GNSS 联合优化。它不会寻找旧成功结果、旧地理关联或旧缓存来顶替本次失败阶段。

本入口强制 `AUTO_EXCLUDE_FAILED_STATIONS=0`，不会因失败自动删除原始数据站点或启动删站恢复监督器。现有的有证据静止时间裁剪、补充连接搜索和原始帧可见性检查仍按原默认规则执行；这与删除失败站点不是同一行为。

几何、融合或地理关联失败时，流程立即停止，保留失败报告，不进入 GNSS 联合阶段。地理关联为 `pending_calibration` 也视为不能进入下一阶段。联合阶段任一验收失败时，总体状态仍为失败。本入口不提供旧缓存复用或自动恢复参数；再次完整运行须给全新输出路径，并保留原失败目录供排查。

当前原始几何入口使用地理关联程序原有默认门槛：水平 RMSE **0.15 m**、水平最大误差 **0.50 m**、垂直 RMSE **0.30 m**、垂直最大误差 **0.75 m**。它没有沿用某些历史运行曾单独设置的 0.30 m 水平 RMSE 上限。GNSS 联合阶段继承本次通过的地理关联门槛；原几何边平移 0.30 m、旋转 1.50° 以及覆盖、冲突、射线等验收规则保持不变。严格门槛可能使当前数据停止，这是应检查的结果，不能靠跳过验收获得“成功”。

成功时 `launch.json` 的 `status` 为 `complete`，`gnss_joint_enu/build_report.json` 的 `stage` 为 `complete`、`status` 为 `georeferenced_candidate_map_complete`。最终静态地图、归档地图、NDT 地图的实际路径看该报告的 `files`；坐标说明看 `map_coordinate_info.path`。不要把第一阶段局部坐标 PCD 当成第二阶段 ENU 成果。

ENU 为固定原点的东、北、天坐标，单位米。`map_coordinate_info.yaml` 记录 CGCS2000 原点与高程含义，是本项目坐标元数据，**不是**可直接替代 Autoware `map_projector_info.yaml` 的文件。成功产物仍为通过项目既定检查的候选地图，在线定位与独立绝对精度验收需另行完成。

## 8. 可移植入口与旧说明的关系

新电脑优先按本文操作。项目中其他历史说明和示例绝对路径保留用于技术追溯，不能作为新运行的输入目录。旧脚本 `build_all_runs.sh` 现在支持 `DATA_ROOT` 与 `PYTHON_EXECUTABLE` 环境变量，未设置时保留原先默认值；它本身只完成几何建图与地理关联。新可移植入口显式设置这两个变量、选择本次 GNSS 配置，并串联 GNSS 联合 ENU 阶段。

运行中不要修改源码或正在使用的配置。文件校验失败时，先确认传输完整性和 GPU 安装回执；不要批量重写摘要以掩盖未知源码变化。可编辑选圈配置不等于算法参数或质量门槛可任意变更，实际运行会冻结输入选择与标定。

依赖来源、安装联网要求和本次验证范围另见 [DEPENDENCIES_HUMBLE.md](DEPENDENCIES_HUMBLE.md)。迁移后的 `PORTABLE_MANIFEST.json` 和 `source_snapshot.json` 为当前校验依据，旧 `PROJECT_FILES.sha256`、`MIGRATION.json` 等记录保留作历史来源证据，不是本次更新后的文件清单。
