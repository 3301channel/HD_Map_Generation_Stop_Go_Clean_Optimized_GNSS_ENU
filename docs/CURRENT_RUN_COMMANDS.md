# 当前建图运行命令速查

更新：2026-11-24。项目：`/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized`。

**当前不使用GNSS位置约束联合位姿图。等杆臂精确标定后再开发、启用该功能。** 本文的“联合优化”均指点云几何位姿图优化；GNSS目前用于采集分段辅助和建图后的地理关联。执行本文命令不会启用GNSS联合优化。

GNSS配置采用CGCS2000、参考历元2000.0，估算杆臂为雷达坐标系 `[-2.1, -0.32, -0.2]` 米。这个值仅用于当前地理关联，尚未精确标定，不能据此宣称厘米级绝对精度。本文只保存命令，不自动执行。

## 1. 选择运行方式

| 方式 | 导入与配准 | 后续阶段 | 使用条件 |
| --- | --- | --- | --- |
| 从头建图：CPU | 4进程导入，16进程配准 | 几何优化、融合、地理关联 | 选定圈号，从原始bag开始 |
| 从头建图：GPU串行 | 4进程导入，单进程GPU配准 | 同上 | `COARSE_WORKERS=0` |
| 从头建图：CPU/GPU流水线 | 4进程导入，2个CPU粗配准进程与1个GPU精配准进程重叠执行 | 同上 | `COARSE_WORKERS=2`，需要显式设置 |
| 当前增量建图 | 复用736旧站及21,048对缓存，仅导入run06_rtk的154站并搜索新站相关点对 | 全图重新优化、融合、地理关联 | 指定的旧父地图和兼容策略；共890站 |
| 同一批数据的配准中断恢复 | 复用已写入原生checkpoint的点对，补算剩余匹配 | 重新完成配准图求解与验收；低层入口仅续配准 | 站点、数值参数、源码和运行环境保持一致，见第6节 |
| 排除异常站后复用其余配准 | 准备删站迁移包，过滤涉及被排除站的点对，保留其余测量 | 重新配准验收、完整融合和地理关联 | 配准阶段失败的原任务、原生缓存及经审核的兼容策略，见第7节 |
| 仅更新地理关联 | 复用已验收的点云地图和位姿 | 重算地理变换及验收 | 几何建图已完成；不加入GNSS位姿因子 |

新建任务必须使用不存在的输出目录，**不要提前 `mkdir "$OUT"`**。只执行需要的方式，不要顺序执行本文所有示例。后台任务关闭终端后继续运行。

## 2. 从头建图：CPU / GPU串行 / CPU-GPU流水线

以下代码一次选择一种模式。默认示例包含旧五圈及新圈run06_rtk；直接修改 `RUNS` 即可选择其他圈号。只扫描列出的目录，不复用旧站点提取结果或旧点对配准。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
MODE=gpu_pipeline             # cpu、gpu_serial、gpu_pipeline 三选一
RUNS="run01 run02_01 run03_01 run04 run05_rtk run06_rtk"

case "$MODE" in
  cpu)          BACKEND=cpu; REGISTRATION_WORKERS=16; COARSE_WORKERS=0 ;;
  gpu_serial)   BACKEND=gpu; REGISTRATION_WORKERS=1;  COARSE_WORKERS=0 ;;
  gpu_pipeline) BACKEND=gpu; REGISTRATION_WORKERS=1;  COARSE_WORKERS=2 ;;
  *) echo "无效的MODE：$MODE"; exit 1 ;;
esac

RUN_ID=campus_fresh_${MODE}_$(date +%Y%m%d_%H%M%S)
OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID

systemd-run --user --unit="$UNIT" --collect \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  /usr/bin/env BACKEND="$BACKEND" REGISTRATION_WORKERS="$REGISTRATION_WORKERS" \
  COARSE_WORKERS="$COARSE_WORKERS" IMPORT_WORKERS=4 GPU_CACHE_TARGETS=4 \
  NUMEXPR_NUM_THREADS=1 RUNS="$RUNS" \
  GNSS_CONFIG="$PROJECT/config/gnss_cgcs2000.json" \
  AUTO_EXCLUDE_FAILED_STATIONS=0 \
  /bin/bash "$PROJECT/scripts/build_all_runs.sh" "$OUT" &&
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_ALL_RUNS_BUILD.env"
```

说明：

- 示例明确指定CGCS2000配置。`build_all_runs.sh` 的默认GNSS配置仍是历史WGS84配置，不能省略这里的 `GNSS_CONFIG`。
- 示例关闭自动隔离原始bag，质量失败时保留数据并停止；自动补充连接匹配仍保留。脚本默认的自动隔离功能属于特殊恢复流程，不等于通用断点恢复。
- 不设置 `RUNS` 时，入口读取 `config/build_runs.json`；当前该文件只列旧五圈，不含run06_rtk。空字符串不是“全部圈号”。
- 若确需全部数据：将 `config/build_runs.json` 写为 `{"runs": null}`，并移除命令中的 `RUNS="$RUNS"`，确保调用环境中也没有导出 `RUNS`。这会扫描数据根目录全部有效bag，可能包含测试或不希望使用的批次。
- 从头建图入口默认GNSS水平RMSE门限为 **0.15米**，水平最大误差0.50米；垂直RMSE 0.30米、最大误差0.75米。该入口没有通过环境变量覆盖这些门限的功能，不能误以为会沿用增量入口的0.30米水平RMSE。
- 地理关联失败时，已完成的几何地图保留，但整条流程不能算验收通过。
- 选择从头建图会重新扫描原始目录，不自动继承旧父地图的站点排除清单；与下节增量任务的旧站集合不一定完全相同。

## 3. 增量建图：复用旧五圈，追加run06_rtk

这是本次“复用旧站点提取结果和旧点对”的入口。原始bag、旧地图、旧位姿及旧缓存不覆盖。旧点对中失败和歧义记录也保留，缓存不等于已通过的图边。

后端继承父任务：GPU配准1进程、CPU粗配准2进程。**不能用 `BACKEND=cpu` 等环境变量临时切换这批旧缓存的计算方式。** 需要CPU从头建图时使用第2节。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
RUN_ID=campus_incremental_run06_$(date +%Y%m%d_%H%M%S)
OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID

systemd-run --user --unit="$UNIT" --collect \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=MKL_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
  /bin/bash "$PROJECT/scripts/build_incremental_map.sh" \
  --parent-build-report /data/HD_Map_Generation_Stop_Go_Results/campus_resume_20261124_003222/build_report.json \
  --new-bag-root /data/HD_Map_Generation_Stop_Go_Data/run06_rtk \
  --new-session run06_rtk \
  --compatibility-policy "$PROJECT/config/incremental_cache_compatibility_20261126_uniform.json" \
  --datum-confirmation "$PROJECT/config/incremental_run06_datum_confirmation.json" \
  --lever-arm -2.1 -0.32 -0.2 \
  --maximum-horizontal-rmse 0.30 --maximum-horizontal-error 0.50 \
  --maximum-vertical-rmse 0.30 --maximum-vertical-error 0.75 \
  --output-dir "$OUT" &&
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_INCREMENTAL_BUILD.env"
```

此入口重新提取旧、新圈的GNSS消息并统一CGCS2000声明，不重新提取旧圈点云。GNSS水平RMSE使用此前授权的 **0.30米** 门限；配准、原始帧可见性及融合质量门限不随之放宽。

只新增至少一端是新站的点对匹配，随后重新联合优化、验收、完整融合及地理关联。本入口不自动删除站点。

当前首版只接受已验证的“删站缓存父地图”来源，本例父地图满足条件。**暂不支持直接把本次增量输出再次作为下一轮增量父地图。** 请保留父地图、原始提取结果、迁移包及策略引用的旧源码归档；它们都是复用校验的依赖。

## 4. 查看进度、结果与停止

新终端先选择正确的记录文件。下面默认查看增量任务；从头任务改用 `LAST_ALL_RUNS_BUILD.env`。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
source "$PROJECT/LAST_INCREMENTAL_BUILD.env"
# 从头建图改为：source "$PROJECT/LAST_ALL_RUNS_BUILD.env"
journalctl --user -u "$UNIT" -n 40 -f
```

`Ctrl+C` 只退出日志查看，不停止后台建图。查看状态与总报告：

```bash
systemctl --user status "$UNIT" --no-pager
cat "$OUT/build_report.json"
```

初始化时可能尚未生成总报告。使用 `--collect` 的服务结束后可能从systemd卸载，此时仍可查询journal与磁盘报告，不能仅凭“Unit not found”判定成功。

需要停止时：

```bash
systemctl --user stop "$UNIT"
```

增量阶段日志位于 `$OUT/stages/<阶段>/attempt_NNN/`。从头建图通常在 `$OUT/logs/`。最终地图、站点位姿和地理关联文件路径，以 `build_report.json` 中的 `files`、`station_poses`、`georeference.path` 为准，不要假设所有运行方式都输出到顶层 `maps/`。

## 5. 恢复同一次增量任务

先确认原任务已停止，且 `$OUT/incremental_state.json` 存在。使用原来的OUT和完全相同的参数、环境，只增加 `--resume`；不要生成新RUN_ID。若初始化期间停止、尚无状态文件，应使用第3节新建输出目录。

下面保留2026-11-24任务原命令，仅供历史核对，在本次求解器升级后的源码下不能直接使用。**跨源码升级恢复旧run06任务，请使用第11节新图恢复入口，不能执行本节旧 `--resume`。** 第3节新建任务以后恢复时，应使用该任务实际绑定的 `incremental_cache_compatibility_20261126_uniform.json`；历史 `incremental_cache_compatibility.json`、`incremental_cache_compatibility_20261125.json` 及状态中的SHA保留不改。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
source "$PROJECT/LAST_INCREMENTAL_BUILD.env"

systemd-run --user --unit="$UNIT" --collect \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=MKL_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
  /bin/bash "$PROJECT/scripts/build_incremental_map.sh" \
  --parent-build-report /data/HD_Map_Generation_Stop_Go_Results/campus_resume_20261124_003222/build_report.json \
  --new-bag-root /data/HD_Map_Generation_Stop_Go_Data/run06_rtk \
  --new-session run06_rtk \
  --compatibility-policy "$PROJECT/config/incremental_cache_compatibility.json" \
  --datum-confirmation "$PROJECT/config/incremental_run06_datum_confirmation.json" \
  --lever-arm -2.1 -0.32 -0.2 \
  --maximum-horizontal-rmse 0.30 --maximum-horizontal-error 0.50 \
  --maximum-vertical-rmse 0.30 --maximum-vertical-error 0.75 \
  --output-dir "$OUT" --resume
```

恢复范围：

| 阶段 | 当前行为 |
| --- | --- |
| 已完成阶段 | 输入、输出和源码校验通过后复用 |
| 中断的配准 | 新建阶段输出，读取旧逐对checkpoint，只补未完成匹配；图求解重新执行 |
| 中断的导入、GNSS提取 | 保留中断现场，从该阶段重新执行 |
| 中断的融合 | 从融合阶段重新执行，**没有分块恢复** |

该 `--resume` 只适用于增量入口，不能直接追加到 `build_all_runs.sh`。更改源码、参数、后端或已绑定产物后，恢复会拒绝；不要绕过哈希检查。

普通从头任务的配准中断恢复见第6节，排除异常站后的缓存复用见第7节；它们与本节的增量任务 `--resume` 不同。

## 6. 同一批数据：配准中断后恢复

如果中断的是第3节增量任务，优先使用第5节，它会自动续接后续阶段。本节针对普通从头建图产生的原生点对checkpoint。

前提：原任务已停止；站点集合、点云和原始帧证据未改；使用与原任务相同的源码、Python/数值库、后端、工作进程和线程环境。原报告必须包含唯一的配准命令，且原配准目录下存在 `candidate_checkpoint/metadata.json`、`candidates.jsonl` 和 `lock`。没有落盘的内存计算不能恢复。

先填入原构建目录，生成一个**独立的新配准输出目录**，再只检查并打印命令：

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
OLD_BUILD=/data/HD_Map_Generation_Stop_Go_Results/替换为配准中断的原构建目录
RUN_ID=registration_resume_$(date +%Y%m%d_%H%M%S)
REG_OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID

source /opt/ros/humble/setup.bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/python3 -B "$PROJECT/tools/stop_go/resume_registration_checkpoint.py" \
  --build-report "$OLD_BUILD/build_report.json" \
  --output-dir "$REG_OUT" --print-command
```

打印检查只核对源码、命令和检查点文件等前提，完整输入与数值环境绑定会在真正恢复时继续校验。打印检查通过后，在同一终端后台启动。下面的三个线程变量为1，与本文从头建图入口一致；其他来源的任务必须按原checkpoint的 `binding.environment.thread_environment` 恢复，不能凭经验改线程数。

```bash
systemd-run --user --unit="$UNIT" --collect \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=MKL_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=MALLOC_ARENA_MAX=2 \
  /bin/bash -c 'source /opt/ros/humble/setup.bash; exec /usr/bin/python3 -B -u "$1/tools/stop_go/resume_registration_checkpoint.py" --build-report "$2" --output-dir "$3"' \
  _ "$PROJECT" "$OLD_BUILD/build_report.json" "$REG_OUT" &&
printf 'OLD_BUILD=%q\nREG_OUT=%q\nUNIT=%q\n' "$OLD_BUILD" "$REG_OUT" "$UNIT" \
  > "$PROJECT/LAST_REGISTRATION_RESUME.env"
```

查看进度与结果：

```bash
source /home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized/LAST_REGISTRATION_RESUME.env
journalctl --user -u "$UNIT" -n 40 -f
# 配准结束后查看：
cat "$REG_OUT/registration_report.json"
```

此工具读取原报告的配准参数，复用有效落盘点对；保留旧checkpoint，在新输出中继续记录。它只恢复配准阶段，**不会自动执行融合、地理关联，也不会把原build_report更新为完整建图成功**。输出位姿为 `$REG_OUT/station_poses.csv`；后续流水线需要显式接续并绑定新位姿，不能把文件直接覆盖回旧地图目录。

若出现 `resume requires identical source code`，表示原任务与当前代码不一致，应使用匹配的保留源码或另行做兼容迁移；不能仅修改报告中的SHA放行。若报告含多次配准命令，本工具会拒绝歧义来源；增量任务请使用第5节。

## 7. 排除异常站后，复用其余配准并继续建图

此方式先从旧缓存中排除指定站及涉及它的点对，再将剩余测量用于新的图求解。**这里的“删除”是从本次输入集合排除，不执行 `rm` 删除原始bag。** 请保留原bag、旧报告、旧提取点云、原始帧旁车文件和缓存。

当前专用入口要求：

- 原构建报告为配准阶段失败（`status=failed`、`stage=registration`），已有完整且绑定的导入结果及原生候选journal；失败诊断须确认尚未导出验收位姿、初始候选已全部计算完、已有自动补连轮次完整且未改变质量门限。**任意中途停止的配准任务不一定符合删站迁移条件**，也不是对任意已完成地图进行裁剪。
- 至少保留两个站，不能删除原始根节点0；额外运动先验/道路网络来源不受该迁移器支持。
- 排除项必须填写**原报告中的绝对bag路径**，不是 `runXX/Sxxxx` 标签；可多次传入 `--exclude-bag`。
- 新策略须同时匹配当前完整源码和旧缓存来源。新迁移包与新输出目录都必须不存在，且位于旧结果、原bag和源码目录之外。

**2026-11-24核查结果：项目现存 `config/cache_migration_compatibility.json` 绑定旧84项源码，而当前源码为87项，不能直接用于新版。** 以下 `POLICY` 是必须替换的已审核策略路径；本文没有生成新策略。也不能拿 `incremental_cache_compatibility.json` 代替，它使用另一种协议。不要覆盖历史策略文件，否则已存在的旧缓存绑定会失效。

### 7.1 准备删站迁移包

先取得与目标旧缓存及当前项目匹配的独立兼容策略，再填写以下变量。这个准备命令会读取、校验旧证据并写新迁移包，可能耗时；不会启动配准或融合。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
OLD_BUILD=/data/HD_Map_Generation_Stop_Go_Results/替换为配准失败的原构建目录
POLICY=/绝对路径/替换为已审核的删站兼容策略.json
STAMP=$(date +%Y%m%d_%H%M%S)
PACKAGE=/data/HD_Map_Generation_Stop_Go_Results/removal_cache_$STAMP
OUT=/data/HD_Map_Generation_Stop_Go_Results/removal_resume_$STAMP
UNIT=hdmap-removal_resume_$STAMP

# 填写需排除的原始bag绝对路径；多个站点各写一行。
EXCLUDE_BAGS=(
  /data/HD_Map_Generation_Stop_Go_Data/替换圈号/替换异常bag目录
)
EXCLUDE_ARGS=()
for BAG in "${EXCLUDE_BAGS[@]}"; do
  EXCLUDE_ARGS+=(--exclude-bag "$BAG")
done

source /opt/ros/humble/setup.bash
/usr/bin/python3 -B "$PROJECT/tools/stop_go/prepare_cache_migration.py" \
  --build-report "$OLD_BUILD/build_report.json" \
  "${EXCLUDE_ARGS[@]}" \
  --output-dir "$PACKAGE" --compatibility-policy "$POLICY"
```

准备成功后才会生成 `$PACKAGE/manifest.json`。不要在包准备失败后继续启动。可先复核续建命令和绑定，此步骤会读取旧证据，但不启动建图：

```bash
AUTO_EXCLUDE_FAILED_STATIONS=0 \
bash "$PROJECT/scripts/resume_migrated_build.sh" --print-command \
  "$PACKAGE/manifest.json" "$OUT"
```

### 7.2 后台启动剩余完整流程

在上述检查通过后、同一终端执行：

```bash
systemd-run --user --unit="$UNIT" --collect \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  /usr/bin/env AUTO_EXCLUDE_FAILED_STATIONS=0 \
  /bin/bash "$PROJECT/scripts/resume_migrated_build.sh" \
  "$PACKAGE/manifest.json" "$OUT" &&
printf 'OLD_BUILD=%q\nPACKAGE=%q\nOUT=%q\nUNIT=%q\n' \
  "$OLD_BUILD" "$PACKAGE" "$OUT" "$UNIT" > "$PROJECT/LAST_REMOVAL_RESUME.env"
```

查看进度与总报告：

```bash
source /home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized/LAST_REMOVAL_RESUME.env
journalctl --user -u "$UNIT" -n 40 -f
# 退出日志查看后可读取：
cat "$OUT/build_report.json"
```

该入口复用剩余站点的提取结果、旧GNSS锚点和精确点对记录；重新做采集分段、图选择/优化、原始帧验收、完整融合和地理关联。原有自动补连机制在需要时可能增加匹配，不保证剩余点对全部免算。

原任务的CPU/GPU、工作进程、数值环境、阈值和GNSS配置由迁移包重放，不能靠 `BACKEND`、`RUNS`、`GNSS_CONFIG` 临时覆盖。它不会把旧WGS84声明自动纠正为CGCS2000；若旧GNSS基准错误，需要单独解决基准来源，不能把该续建结果称为已经完成CGCS2000纠正。新增圈应使用第3节，不属于删站迁移。

## 8. 标定杆臂后，仅重新做地理关联

当前地图未使用GNSS位姿约束，因此只更新地理关联不必重新融合点云。下例X/Y/Z必须替换为**同一安装状态**下精确测得的雷达原点到定位天线相位中心向量，单位米、原生雷达坐标轴。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
OUT=/data/HD_Map_Generation_Stop_Go_Results/替换为已完成几何建图的目录
source /opt/ros/humble/setup.bash
/usr/bin/python3 -B "$PROJECT/tools/stop_go/finish_vehicle_georeference.py" \
  "$OUT" --lever-arm X Y Z
```

该工具要求几何验收已通过；成功后写入新的地理关联产物并更新总报告，点云文件和站点位姿不变。使用默认0.15米水平RMSE门限，不继承增量任务的0.30米门限；它也不会纠正历史锚点的坐标基准声明。请使用基准正确的产物，并在相关建图任务停止后执行。

不要修改仍被其他增量任务引用的旧父报告，否则其SHA变化会使复用校验失败。未来真正启用GNSS联合位姿优化是另一次算法变更，**不是执行本节命令就能启用**。

## 9. 地理关联通过后，RViz显示地图和实时天线位置

确保已有 `/gnss/fix` 和 `/gnss/quality` 话题，ROS域和中间件与GNSS发布端一致。以下脚本只启动显示，不启动接收器或建图；它从总报告解析实际地图路径。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
OUT=/data/HD_Map_Generation_Stop_Go_Results/替换为CGCS2000地理关联已通过的目录
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
bash "$PROJECT/apps/gnss_live/start.sh" \
  --input-datum CGCS2000 --input-reference-epoch 2000.0 "$OUT"
```

如GNSS发布端使用不同RMW/ROS域，请同步修改上面的环境变量。脚本自动加载RViz配置，显示天线位置、轨迹和定位状态，不输出可靠车头朝向或车辆中心位姿，也不接入激光定位。只检查产物而不打开显示，可在 `start.sh` 后添加 `--check-only`。

## 10. 相关说明

- 详细增量来源与恢复约束：[INCREMENTAL_BUILD.md](/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized/INCREMENTAL_BUILD.md)。
- 旧 `BUILD_ALL_RUNS_GNSS.md` 中的WGS84与旧杆臂描述属于历史配置，本次以本文显式配置为准。
- 命令中的内存限制沿用本机配置；这些限制不代表预计耗时或资源占用保证。
- 所有“建图完成/地理关联通过”仍是项目内部验收，不代表已完成独立道路验收或车辆上线验证。

## 11. 2026-11-25 图求解器续算修复后的独立恢复入口（本次尚未启动）

保留以上历史命令供追溯。本节针对 `campus_incremental_run06_20261124_201027` 的图模型细化失败：890站的旧21,048对及新8,207对测量已齐全，新入口通过审核过的源码升级策略复用全部29,255对。它在新目录重新求图、验收、完整融合和地理关联，不重新测量点对，不自动删站，也不将GNSS加入图优化。原CGCS2000配置、锚点、杆臂和0.30 m水平RMSE门槛保持原绑定。

上一版本 `campus_graph_recovery_run06_20261125_145909` 在第23组优化达到400次函数评估限制后失败。旧 `graph_upgrade_compatibility.json` 和旧恢复示例仅适用旧版本，升级后不能直接使用。**本次须新OUT、无 `--resume`，仍以原始增量失败报告为来源；旧任务前22组图优化也全部重算，复用的是29,255对测量。** 不得修改旧策略、旧包或旧状态以绕过源码校验。

下列是正式项目部署及兼容策略核验通过后的启动命令；写入文档不表示任务已经启动。命令保持原线程和内存分配环境，并移除原本未设置的 `CUDA_VISIBLE_DEVICES`、`PYTHONHASHSEED`，避免继承用户服务环境造成严格校验失败。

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
  --output-dir "$OUT" && \
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_GRAPH_RECOVERY.env"
```

新终端查看完整进度：

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
source "$PROJECT/LAST_GRAPH_RECOVERY.env"
journalctl --user -u "$UNIT" -n 40 -f
```

`Ctrl+C`只退出日志查看；主动停止任务用 `systemctl --user stop "$UNIT"`。报告是 `$OUT/build_report.json`，实际地图路径以报告为准。这个新入口自身的同版本阶段恢复、来源升级约束及完整命令见 [GRAPH_RECOVERY.md](GRAPH_RECOVERY.md)。它不支持融合分块续算；不要把旧增量状态的源码摘要改成新摘要以强行恢复。
