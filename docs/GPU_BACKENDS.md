# CPU / GPU 建图后端

正式入口支持 `--backend cpu|gpu`；四批数据启动脚本使用 `BACKEND=cpu|gpu`。默认CPU。GPU模式启用已经开发并验证的加速组件，整条建图流水线仍有CPU阶段。

| 阶段 | CPU模式 | GPU模式 |
|---|---|---|
| 录包导入、过滤、体素采样 | 原CPU | 原CPU |
| 粗点云法向、FPFH、全局初值生成 | 原CPU | 原CPU，保护FPFH及候选生成 |
| 精配准点云法向 | 原CPU | 严格半径、中心化双精度CUDA计算 |
| 粗／精／反向GICP | Open3D CPU | NaN修复版Cupoch GPU，内部单精度 |
| 可观测性最近邻 | 原CPU | 双精度CUDA，疑义边界显式CPU修复 |
| 五帧射线角度掩码 | 原CPU | 双精度CUDA，等距／判定边界显式CPU修复 |
| GICP评分、图优化、最终表面确认、地图融合与独立验收 | 原CPU | 原CPU；表面确认中的角度掩码使用GPU |

GPU法向只作用于精配准点云，没有替换供FPFH使用的粗点云法向，因此不会引入前轮法向符号变化对FPFH的影响。GPU GICP及精配准法向属于数值实现变更，其输出仍需经过原来的质量门槛；没有放宽阈值、跳过候选或删除原始证据帧。

## 启动命令（二选一）

只选择 `run01_01、run02_01、run03_01、run04`，原始包不移动。结果目录必须是新目录。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
OUT=/data/HD_Map_Generation_Stop_Go_Results/cpu_$(date +%Y%m%d_%H%M%S)
BACKEND=cpu bash "$PROJECT/scripts/build_selected_four_runs.sh" "$OUT"
```

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
OUT=/data/HD_Map_Generation_Stop_Go_Results/gpu_$(date +%Y%m%d_%H%M%S)
BACKEND=gpu bash "$PROJECT/scripts/build_selected_four_runs.sh" "$OUT"
```

CPU脚本默认16个配准进程，GPU首版要求1个配准进程，避免多个进程争抢同一GPU。`GPU_CACHE_TARGETS=4`控制有界目标缓存。GPU库或驱动不满足要求时，在导入数据前失败并写入 `logs/gpu_preflight.log`，不会静默退回CPU。缺少对应点仍按原逻辑视为未知；显式CPU边界修复的计数记录在后端诊断中。

完整后台运行和进度命令见 [BUILD_SELECTED_FOUR_RUNS.md](BUILD_SELECTED_FOUR_RUNS.md)。本轮没有启动全量建图。

## 本轮验证

328项既有CPU回归通过（1项跳过），后续CLI／稳定结构相关测试另外通过。新GPU运行时通过3组近邻和14组五帧射线固定输入测试，检查完整报告、逐点掩码、边界守卫和缓存驱逐。

三对历史实采逐对执行CPU→GPU→CPU，每轮重新初始化缓存。粗点云、粗法向、FPFH、描述子及生成初值的摘要一致；精点云坐标一致，GPU精法向的邻域集合／计数和稳定性检查通过。接受模式、原始帧结论及既有GICP回归门槛通过；234次GPU GICP无非有限／非刚体输出。

78个候选的接受和原始帧门槛结论一致；接受模式相对CPU最大差约0.0068毫米／0.0000065°，这只是实现间差异。33个raw报告的连续数值并非逐位相同，3个候选的附加拒绝理由有差异，已保留原始诊断。独立审查见 `experiments/gpu_backend_integration_20261120/AUDIT_FINAL.md`。

| 站对 | CPU两轮均值 | GPU | 比值 |
|---|---:|---:|---:|
| new_adjacent_success | 19.86秒 | 7.14秒 | 2.78倍 |
| old_cross_success | 13.41秒 | 6.44秒 | 2.08倍 |
| new_skip_raw_conflict | 23.33秒 | 6.14秒 | 3.80倍 |

这些是单进程站对配准测试，包含预处理、配准、评分和证据检查，初始化及诊断开销另列。**不代表全图提速，也没有证明一块GPU比16进程CPU更快。** 样本来自旧配准检查点，其中两站对涉及仍在使用的run03_01；没有覆盖所有新554包，更不是独立地图精度认证。完整数据见 `experiments/gpu_backend_integration_20261120/integrated_v2.json`。

第一次试跑因测试文件更新触发冻结校验而停止；v1在首对通过后遇到测试脚本路径变量被耗时变量覆盖的问题。失败记录保留在开发目录。修复脚本并冻结后，v2三对完整通过；本表只使用v2结果。

## 代码与版本

- `tools/stop_go/mapping_backend.py`：主后端、GPU精法向和GICP；`gpu_gicp.py`加载项目内修复库并核对SHA。
- `validation_backend.py`／`gpu_validation.py`：近邻、五帧掩码、有界缓存、线程串行和边界修复。
- `register_stations.py`／`joint_registration.py`：参数接线、GPU单进程、正常与失败报告；FPFH和候选生成算法保留。
- `runtime/cupoch_patched/`：带许可证和构建来源的修复运行库。当前面向本机Python3.10、CUDA12.8和RTX4000 Ada（sm89）。
- `versions/pre_gpu_20261120/`：修改前CPU项目副本。新版 `source_snapshot.json` 和 `PROJECT_FILES.sha256` 绑定新源码和运行库。

旧候选缓存与新版数值代码绑定不一致，应从新的结果目录重新运行。历史独立实验中的冻结路径属于旧版本，不能用改过的正式源码冒充原实验基线。

只复验小样本，不启动建图：

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
EXP="$PROJECT/experiments/gpu_backend_integration_20261120"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/python3 -B "$EXP/validate_integration.py" --project "$PROJECT" \
  --output "/tmp/gpu_integration_$(date +%Y%m%d_%H%M%S).json"
/usr/bin/python3 -B "$EXP/test_gpu_runtime_smoke.py" --run-gpu \
  --output "/tmp/gpu_boundaries_$(date +%Y%m%d_%H%M%S).json"
```

实采复验需保留历史检查点、其点云／原始帧及 `/home/cnne/codex/gpu_gicp_fix_20261120/bench` 中的冻结解码器和策略。正式建图运行不依赖这个实验目录。
