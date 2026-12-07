# 完整建图命令：独立干净项目

以下命令由你自行执行。前台与后台方式选择一种；准备项目时未执行这些命令。

## 1. 推荐：后台从头建图

复制整段到终端。输出目录使用新名称，不要预先 mkdir；若名称已存在，程序会拒绝覆盖。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
RUN_ID=clean_campus_$(date +%Y%m%d_%H%M%S)
OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID

systemd-run --user --unit="$UNIT" \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G \
  --property=MemorySwapMax=8G \
  /bin/bash "$PROJECT/scripts/build_campus_698.sh" "$OUT" &&
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_BUILD.env"
```

资源上限沿用本机原方案。`LAST_BUILD.env` 只在后台任务成功提交后保存；提交成功不代表建图已通过。退出聊天不影响该任务；操作系统重启会中断任务，用户服务是否跨注销保留由本机用户服务配置决定。

## 2. 查看进度

```bash
source /home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized/LAST_BUILD.env
journalctl --user -u "$UNIT" -f
```

按 Ctrl+C 只退出日志查看。

```bash
systemctl --user status "$UNIT" --no-pager
tail -F "$OUT/logs/import.log" "$OUT/logs/registration.log" "$OUT/logs/fusion.log"
cat "$OUT/build_report.json"
```

尚未开始的阶段没有对应日志。完整成功需总报告 `status=candidate_map_complete`、`stage=complete`，阶段失败会停止后续执行。

## 3. 可选：前台运行

如果已经使用后台方式，不要再执行这段启动第二份任务。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
OUT=/data/HD_Map_Generation_Stop_Go_Results/clean_campus_$(date +%Y%m%d_%H%M%S)
bash "$PROJECT/scripts/build_campus_698.sh" "$OUT"
```

前台方式不会写 `LAST_BUILD.env`，使用当前终端中的 `OUT` 查看阶段日志；关闭终端可能终止任务。

## 4. 只检查展开命令，不启动建图

```bash
bash /home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized/scripts/build_campus_698.sh \
  --print-command /data/HD_Map_Generation_Stop_Go_Results/unused_clean_example
```

该方式检查冻结源码、清单及 bag 目录存在，不导入点云、不创建地图结果目录；不等于完整运行验证。

## 5. 结果与计算范围

```text
$OUT/build_report.json
$OUT/registration/station_poses.csv
$OUT/registration/registration_report.json
$OUT/maps/archive_map.pcd
$OUT/maps/static_map.pcd
$OUT/maps/ndt_map_0.15m.pcd
$OUT/maps/map_report.json
```

固定清单698站，全部从头计算，未配置旧缓存恢复。每份包使用实际完整选定静态时段；`maximum-duration=0` 表示不额外限制时长。导入、配准和融合参数保持旧完整入口一致，真实道路高差不会通过水平先验强行消除。

代码不依赖旧项目目录，但仍依赖清单列出的 `/data` 原始录包和本机 ROS/Python 环境。新数据需另建清单和版本绑定。详情见 [README](README.md) 及 [函数阅读指南](docs/建图流程与函数调用详解.md)。
