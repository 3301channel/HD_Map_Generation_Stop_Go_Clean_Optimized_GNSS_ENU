# run06_rtk 增量建图

本次以 `campus_resume_20261124_003222` 为父地图，保留其736站的编号、顺序、物理ID、点云和原始可见性证据路径，复用21,048对精确候选测量，追加 `run06_rtk` 的154个bag，共890站。只导入新圈点云，不复制旧圈大文件；拒绝或有歧义的旧候选仍保留原状态，缓存不会被当作已通过的图边。

合并后重新提取GNSS、识别采集分段、搜索新站相关候选、联合图选择与优化、执行全部配准验收、完整融合及地理关联。旧地图、旧位姿、原始bag和旧配置不修改，结果写入独立新目录。

## 后台启动

先确认录制已停止。以下新建任务命令使用2026-11-25求解器续算修订对应的独立兼容策略及原用户确认记录，要求该策略已生成并验证；三个数值线程变量固定为1，与父缓存保持一致。内存软限制52G、硬限制56G、交换空间上限8G。不要预先创建输出目录。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
RUN_ID=campus_incremental_run06_$(date +%Y%m%d_%H%M%S)
OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_INCREMENTAL_BUILD.env"

systemd-run --user --unit="$UNIT" --collect \
  --working-directory="$PROJECT" \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=NUMEXPR_NUM_THREADS=1 \
  /usr/bin/bash "$PROJECT/scripts/build_incremental_map.sh" \
  --parent-build-report /data/HD_Map_Generation_Stop_Go_Results/campus_resume_20261124_003222/build_report.json \
  --new-bag-root /data/HD_Map_Generation_Stop_Go_Data/run06_rtk \
  --new-session run06_rtk \
  --compatibility-policy "$PROJECT/config/incremental_cache_compatibility_20261126_uniform.json" \
  --datum-confirmation "$PROJECT/config/incremental_run06_datum_confirmation.json" \
  --lever-arm -2.1 -0.32 -0.2 \
  --maximum-horizontal-rmse 0.30 --maximum-horizontal-error 0.50 \
  --maximum-vertical-rmse 0.30 --maximum-vertical-error 0.75 \
  --output-dir "$OUT"
```

脚本自动加载ROS 2 Humble；离线建图无需启动雷达驱动或RViz。`LAST_INCREMENTAL_BUILD.env` 仅记录本次 `OUT`、`UNIT`，供新终端查看或恢复，不能代替成功报告。

## 查看进度与停止

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
source "$PROJECT/LAST_INCREMENTAL_BUILD.env"
journalctl --user -u "$UNIT" -n 40 -f
```

每阶段的导入、配准、融合进度同时写入日志和systemd journal。退出上面的日志查看只需 `Ctrl+C`，不会停止建图。需要主动停止时另执行：

```bash
systemctl --user stop "$UNIT"
```

主报告为 `$OUT/build_report.json`；各次阶段日志位于 `$OUT/stages/<阶段>/attempt_NNN/`。最终地图、位姿及地理关联的准确路径以主报告中的绑定为准，不固定为顶层 `maps/` 或 `registration/`。

## 恢复同一次任务

仅在原任务已经退出后执行。加载原来的 `OUT` 和 `UNIT`，不要生成新的RUN_ID；参数和数值环境保持不变，仅增加 `--resume`。独占锁会阻止同一输出目录被并发构建。

下方保留2026-11-24任务的原策略路径，仅供历史恢复核对，在本次升级后的源码下不能直接使用。按上方新版本创建的增量任务恢复时，须使用其原始 `incremental_cache_compatibility_20261126_uniform.json` 路径。**普通 `--resume` 不能跨源码升级；旧run06增量失败任务及145909图恢复任务应走 [GRAPH_RECOVERY.md](GRAPH_RECOVERY.md) 的新独立输出入口。** 该入口仍从原始增量失败来源复用29,255对测量，但旧前22组图优化全部重算。不得替换旧状态中的源码摘要或策略绑定。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
source "$PROJECT/LAST_INCREMENTAL_BUILD.env"

systemd-run --user --unit="$UNIT" --collect \
  --working-directory="$PROJECT" \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=NUMEXPR_NUM_THREADS=1 \
  /usr/bin/bash "$PROJECT/scripts/build_incremental_map.sh" \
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

已完成阶段须通过输入和输出SHA校验才能复用。中断的配准使用新输出目录，显式载入旧原生候选检查点；中断的导入、GNSS提取或融合会保留失败现场，并从该阶段重新执行。**融合不支持按点云分块续算。** 源码、兼容策略、父报告、参数或已完成产物改变时会拒绝恢复，不会静默使用不匹配缓存。

## 本次坐标声明和范围

`config/incremental_run06_datum_confirmation.json` 留存了设备检查、用户确认及千寻8003/AUTO来源依据。旧run05_rtk的WGS84声明在新产物中更正为CGCS2000，参考历元2000.0；旧文件保留原样，原声明及新声明通过 `inputs/datum_reclassification.json` 关联。所有GNSS锚点以统一配置重新提取。这是**坐标声明纠正，不是执行WGS84到CGCS2000的物理坐标转换**，也不能据此证明绝对定位精度。

本次固定杆臂为 `[-2.1, -0.32, -0.2]` m。拟合站和检查站均使用用户授权的水平RMSE **0.30 m**、水平最大误差 **0.50 m**；垂直RMSE **0.30 m**、垂直最大误差 **0.75 m**。配准与融合门槛继承父构建记录，没有随GNSS门槛放宽。

首版增量缓存仅支持本次这种由已验证删站缓存支撑的完整父地图。其他父来源会在导入前拒绝；继续把本次增量输出作为下一轮增量的父地图，需要扩展来源验证，不能绕过现有校验。新建任务使用的 `config/incremental_cache_compatibility_20261126_uniform.json` 绑定完整旧/新源码及批准的变化；历史 `incremental_cache_compatibility.json`、`incremental_cache_compatibility_20261125.json` 保留不变，父源码摘要不会被新摘要冒充。

成功后主报告仍保留 `release_approved=false`、`independent_validation=not_run`、`online_localization_verified=false`。地理关联通过后可由GNSS地图显示入口读取；这不代表已完成车辆部署验收。本入口不自动删站，也不修改PBOX设置。
