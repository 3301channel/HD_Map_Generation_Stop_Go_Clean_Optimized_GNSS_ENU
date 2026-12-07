# 孤立站点自动剔除与缓存续建

`scripts/build_all_runs.sh` 和 `scripts/resume_migrated_build.sh` 默认启用此功能，原后台启动命令可以继续使用。设置 `AUTO_EXCLUDE_FAILED_STATIONS=0` 可关闭。直接运行 `tools/stop_go/build_vehicle_map.py` 不启用该外层流程。

正在运行的旧进程不会被热更新，也不会被此代码安装中断。

## 自动处理顺序

1. 正常配准与补充匹配完成后，读取完整失败诊断。
2. 仅当最终连接约束明确指出某个**单站采集段**仍不足、且证据能绑定到对应原始包时，选择一站剔除。不把一对匹配失败、零候选或任意可见性冲突当成坏站。
3. 准备并验证新的缓存迁移包，保留其余站点原编号、逐对配准结果、候选备选和补充匹配记录；只过滤被剔除站点参与的配准对。
4. 核对原始包内容后，将整包原子移动到 `/data/HD_Map_Generation_Stop_Go_Excluded/auto_station_recovery/<圈号>/<原目录名>--<内容标识>`。原始内容保留，可恢复；移出后后续扫描不再选中。
5. 在新输出目录继续执行全局图求解、原始帧可见性检查、融合及 GNSS 关联。失败的旧输出保留。

默认每次监督任务最多剔除 5 站，且累计不超过初始输入的 2%；不移除第一站，不清空某一圈，不降低质量阈值。无法明确归因、缓存校验失败、融合失败、内存不足、手动中止等情况会停止，不能靠不断删站绕过验收。

剔除改变采集覆盖范围，生成的仍是待独立验收的候选地图。此流程不替代独立精度和行车定位测试。

## 输出和进度

假设原输出为 `$OUT`：

- 审计：`${OUT}_auto_recovery/recovery_report.json`，含原因、输入证据、备份位置、每次命令及最终输出。
- 缓存：`${OUT}_auto_recovery/package_01/manifest.json`，后续编号递增。
- 续建：`${OUT}_auto01`、`${OUT}_auto02`，各自保留阶段日志和 `build_report.json`。
- 同一个后台服务的日志会包含全部续建过程；原 `$OUT` 不会被新地图覆盖。

```bash
source /home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized/LAST_ALL_RUNS_BUILD.env
journalctl --user -u "$UNIT" -n 30 -f
```

查看审计与最终输出（原任务尚未由新入口监督时，文件不存在）：

```bash
cat "${OUT}_auto_recovery/recovery_report.json"
```

## 接管已结束的失败任务

只需指定失败任务的输出目录。该命令会执行续建，不是预览：

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
FAILED_OUT=/data/HD_Map_Generation_Stop_Go_Results/实际失败输出目录
RECOVERY_UNIT=hdmap-recovery-$(date +%Y%m%d_%H%M%S)
systemd-run --user --unit="$RECOVERY_UNIT" \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  /usr/bin/env NUMEXPR_NUM_THREADS=1 \
  /bin/bash "$PROJECT/scripts/auto_recover_build.sh" "$FAILED_OUT"
journalctl --user -u "$RECOVERY_UNIT" -n 30 -f
```

如果原任务仍在运行，可以在脚本参数末尾追加它的 `$UNIT`，先等待该任务退出，再检查是否符合自动剔除条件。不要同时对同一任务启动多个监督进程。

手动停止后台服务会终止子进程，并阻止自动剔除。也可创建 `${OUT}_auto_recovery/STOP`，阻止下一次剔除/启动；停止正在计算的子进程应使用 `systemctl --user stop "$UNIT"`。异常中断后，已有审计不会自动重复启动，请先检查审计中的最后阶段、备份和命令。

## 代码和测试

- `apps/auto_station_recovery/policy.py`：严格判定可归因单站与数量上限。
- `quarantine.py`：校验包内容、无覆盖原子移动、持久化收据和幂等检查。
- `cache_chain.py`：支持原始失败任务及已迁移任务继续投影缓存，保留新增补充匹配。
- `supervisor.py`：控制顺序、独占锁、中断处理、审计及完整建图续建。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
/usr/bin/python3 -B -m unittest discover -s "$PROJECT/apps/auto_station_recovery/tests"
```

测试仅对临时模拟目录执行移动，不删除实采包，不启动全量建图。
