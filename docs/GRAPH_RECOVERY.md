# 图支持约束闭合修复后的独立恢复

最新修订：全部候选及支持扩展轮从首轮统一使用LSMR atol/btol=1e-10，外层gtol=1e-10、ftol/xtol=1e-12，避免只有预算耗尽的候选得到充分求解。目标、权重、根节点及地图/歧义验收门限不变；仍保留2400次预算上限。若严格求解后仍存在不同位姿模式，必须拒绝，不能按相同支持ID合并。按要求仅静态审查，未运行测试；下文测试及旧参数为历史记录。使用新策略、新OUT恢复。

2026-11-26当前修订：首轮保持原求解参数；耗尽400次后，对有限结果收紧内部LSMR的atol/btol至不大于1e-10，保持外层收敛条件和全部几何验收门限。最多6轮、累计2400次nfev；目标显著上升或连续两轮目标和最优性均无改善时停止失败。这不是耗时上限，不保证全部候选能收敛。仅静态审查，按用户要求未运行测试；下文既有测试数字属于历史版本。旧策略和结果保持原样，新版本须使用新策略及新OUT启动。

当前版本修复 `ambiguous_joint_consensus`：优化后新增匹配必须进入下一轮图优化，支持集合稳定后才能计票。最多4轮，保留所有原始测量；若已有候选被替换、丢失或支持仍未稳定则拒绝。原等价、残差、原始帧及歧义门限保持不变，不通过相同支持ID直接合并不同位姿。按用户要求未运行本次测试。

这次失败结果位于 `/data/HD_Map_Generation_Stop_Go_Results/campus_incremental_run06_20261124_201027`。890站的导入、GNSS提取、采集分段和候选测量已经完成：旧缓存21,048对，新原生检查点8,207对，共29,255对。失败发生在后续图模型细化，不能把缓存当作已通过的地图。

`build_graph_recovery.py` 使用审核过的图阶段源码升级策略，在**独立新目录**恢复全部精确测量，重新运行图选择、优化、全部最终配准验收、完整融合与GNSS地理关联。它不重新导入点云、不重新测量点对、不自动删站，也不把GNSS加入联合图优化。图优化在CPU执行，原注册命令的GPU后端和数值验收参数保持不变。

上一版本恢复 `campus_graph_recovery_run06_20261125_145909` 在第23组图优化达到400次函数评估限制后失败。本次使用新求解器版本和新策略，但失败来源仍指向最初的增量任务；不能将上一次图恢复报告作为 `--failed-build-report`。**29,255对点对测量全部复用；上一版本前22组图优化也会重新计算，不从第23组直接接续。**

## 本次续算修复与实采验证

第23组原400次计算结束时，数值最优性指标为1.28485×10⁻⁸，略高于原收敛门限1×10⁻⁸；几何残差在门限内仍不能当作已收敛。现在仅在预算耗尽且结果有限时，从该参数向量续算一次，每轮最多400次，总上限800次。目标函数、原始初值参考、测量、权重、根节点、稀疏结构和收敛容差保持不变；没有复用SciPy内部信赖域状态。第二次仍不收敛会继续拒绝，不能跳过该候选。

131项回归通过，1项可选夹具测试跳过。真实第23组续算141次后收敛（总541次），最大边残差0.243151 m / 0.800650°，原0.30 m / 1.5°门限全部通过；第24至32组也全部收敛并通过原门限。第1组对照位姿和残差与上一版逐位一致。此次只做候选图数值验证，未启动全量建图，未完成全局唯一性、原始帧可见性、融合或地理关联验收。

日志出现 `pose graph optimizer: evaluation budget exhausted; one bounded warm restart on the unchanged objective` 表示触发一次有界续算。`nfev` 显示两轮累计次数，逐轮状态与cost/optimality记录在 `optimizer.diagnostics.bounded_solver_restart`。

## 第一版初始化修复的历史验证

真实缓存精确重建了失败时的32组初值，第一组的候选编号及残差与旧诊断完全一致。7,324条原始测量均通过严格SE(3)检查；连乘得到的67个初始旋转出现约2.27×10⁻⁵的最大正交性偏差，原程序因此在优化前停止。

修复位于 `tools/stop_go/pose_graph_optimizer.py`：仅对未通过原检查、且奇异值偏差不超过10⁻⁴的非根节点初始旋转投影到SO(3)。测量、平移、根节点及验收门限不变；明显缩放、反射和损坏矩阵仍被拒绝。修复明细写入优化器诊断。

125项针对性回归通过，1项因未提供可选33站夹具跳过。32组真实初值全部通过准备检查；原失败第一组890节点、7,324条边在82次函数评估后收敛，最大边残差0.2393 m / 0.8003°，通过原0.30 m / 1.5°门限。这仅验证当时的初始化故障已修复，不能替代完整图唯一性、原始帧可见性、融合与地理关联验收，也不是地图绝对精度结论。

以上是第一版初始化修复的验证记录，不是本次求解器续算修订的测试结果。旧 `config/graph_upgrade_compatibility.json` 及其恢复示例属于上一版本；该策略、旧恢复包和旧状态保留不改，在本次升级后的源码下不能直接使用。新策略仍绑定原始87项源码归档与完整新版89项源码，明确记录批准变化。

## 来源和坐标声明

恢复包明确绑定旧失败报告、旧状态、旧候选包、原生检查点完整哈希链、站点及原始可见性证据、旧源码归档和经批准的新源码。旧日志、旧报告、旧源码摘要及候选metadata保持原样，不通过修改旧摘要来冒充同一生产版本。新结果使用独立的 `graph_recovery_state.json`，原阶段收据仅列为已验证复用证据。

原CGCS2000配置、参考历元2000.0、用户确认记录、datum重分类记录、249个可用GNSS锚点及采集分段均按原路径和SHA复用。这次没有再次改坐标声明，也没有执行物理基准转换。地理关联固定沿用原请求中的杆臂 `[-2.1, -0.32, -0.2]` m、水平RMSE 0.30 m、水平最大误差0.50 m、垂直RMSE 0.30 m和垂直最大误差0.75 m。

## 后台启动

以下命令要求正式项目已部署经验证的求解器修复，且新 `config/graph_upgrade_compatibility_20261126_uniform.json` 已绑定准确的旧/新源码和批准变更。本次仅准备命令，尚未启动恢复。必须选择新OUT，不要预先创建输出目录。命令保持原线程和内存分配环境，并移除原本未设置的 `CUDA_VISIBLE_DEVICES`、`PYTHONHASHSEED`，避免继承用户服务环境造成严格校验失败。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
RUN_ID=campus_graph_uniform_recovery_run06_$(date +%Y%m%d_%H%M%S)
OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID
systemd-run --user --unit="$UNIT" --collect \
  --working-directory="$PROJECT" \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=NUMEXPR_NUM_THREADS=1 \
  /usr/bin/env -u CUDA_VISIBLE_DEVICES -u PYTHONHASHSEED MALLOC_ARENA_MAX=2 \
  /usr/bin/bash "$PROJECT/scripts/build_graph_recovery.sh" \
  --failed-build-report /data/HD_Map_Generation_Stop_Go_Results/campus_incremental_run06_20261124_201027/build_report.json \
  --compatibility-policy "$PROJECT/config/graph_upgrade_compatibility_20261126_uniform.json" \
  --output-dir "$OUT" &&
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_GRAPH_RECOVERY.env"
```

启动器自动加载ROS 2 Humble。独占锁传递给子进程，避免主进程异常退出而子进程尚活时重复启动。所有阶段进度同步写入独立日志和systemd journal。开始时会重新校验源文件和完整检查点，可能有数分钟没有逐对进度；随后从完整缓存恢复候选，进入联合优化。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
source "$PROJECT/LAST_GRAPH_RECOVERY.env"
journalctl --user -u "$UNIT" -n 40 -f
```

`Ctrl+C` 只退出日志查看；主动停止任务使用 `systemctl --user stop "$UNIT"`。

## 恢复这次新任务

仅当上方新求解器任务已经启动并退出后，才能在相同源码、策略、输入和环境下执行本节。`LAST_GRAPH_RECOVERY.env` 必须指向该次新的 `campus_graph_solver_recovery_run06_*` 输出，不能仍指向145909旧任务。**普通 `--resume` 不能跨源码升级**：不得对旧增量结果或旧图恢复目录套用此命令，也不得改写旧策略、包或状态中的摘要。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
source "$PROJECT/LAST_GRAPH_RECOVERY.env"
systemd-run --user --unit="$UNIT" --collect \
  --working-directory="$PROJECT" \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=NUMEXPR_NUM_THREADS=1 \
  /usr/bin/env -u CUDA_VISIBLE_DEVICES -u PYTHONHASHSEED MALLOC_ARENA_MAX=2 \
  /usr/bin/bash "$PROJECT/scripts/build_graph_recovery.sh" \
  --failed-build-report /data/HD_Map_Generation_Stop_Go_Results/campus_incremental_run06_20261124_201027/build_report.json \
  --compatibility-policy "$PROJECT/config/graph_upgrade_compatibility_20261126_uniform.json" \
  --output-dir "$OUT" --resume
```

已完成阶段须通过绑定校验才能跳过。未完成的配准使用新attempt，从完整候选包重新求图，不重新测量点对；未完成的融合从整个融合阶段重跑，**没有分块续算**。若图诊断要求额外点对测量，本入口必须拒绝，不能放宽验收或暗中补采候选。

主报告是 `$OUT/build_report.json`，日志在 `stages/<阶段>/attempt_NNN/`。最终点云、位姿和地理关联路径以主报告绑定为准。完成后仍为候选地图，保留 `release_approved=false`、`independent_validation=not_run`、`online_localization_verified=false`。
