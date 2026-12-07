> 2026-11-21：自动静态时间段检查与连接补配准已同步并默认开启，仍运行本目录自己的源码。原CPU/GPU命令不变，详见 [自动修复说明](README.md)。

> 本副本已默认启用目标FFT缓存和原生逐对保存。CPU/GPU流水线默认关闭；启用方式与验证限制见 REGISTRATION_OPTIMIZATION.md。

# run01_01、run02_01、run03_01、run04 从头建图命令

2026-11-20 检查：目录分别有 128、140、183、103 个包，共 **554** 个。run04 作为补录 session 参与，不假定它是一圈，不强加首尾闭环或运动先验。启动时重新按各批次 bag 元数据起始时间生成明确清单，因此将来增删目录中的包后，以启动日志打印的实际数量为准。

命令与启动脚本已整理，指定异常包已按要求删除；本次更新没有启动全量建图。原来的 `build_campus_698.sh` 仍对应旧数据；本次请使用 **`build_selected_four_runs.sh`**。

## 1. 数据范围已更新

已按用户要求删除 `run04/S000_20261119_103950` 整个录包目录，不需要再执行该包的 reindex。其余数据保留，四批合计554包。启动脚本动态扫描指定四个目录，会自动排除已删除目录；不需要修改数值代码或旧698站清单。

## 2. 只检查选择清单和展开命令（推荐先做）

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
bash "$PROJECT/scripts/build_selected_four_runs.sh" --print-command \
  /data/HD_Map_Generation_Stop_Go_Results/check_selected_four_runs
```

该步骤只校验源码、读取bag元数据，并在 `config/selected_runs/` 写入带唯一文件名的清单与SHA-256绑定，不读取点云帧、不创建结果目录、不启动建图。当前数据未变时应打印 `128/140/183/103`、总数554。它不是质量或完整性验收。真正启动时会再次生成本次运行自己的清单。

## 3. 后台从头建图

检查通过后，复制整段执行。不要提前创建 `$OUT`。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
RUN_ID=four_runs_$(date +%Y%m%d_%H%M%S)
OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID

systemd-run --user --unit="$UNIT" \
  --setenv=IMPORT_WORKERS=2 --setenv=COARSE_WORKERS=0 \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G \
  --property=MemorySwapMax=8G \
  /bin/bash "$PROJECT/scripts/build_selected_four_runs.sh" "$OUT" &&
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_FOUR_RUNS_BUILD.env"
```

执行范围只有指定四个目录；run01、run02、run03 等其他目录不会加入。数据导入、候选配准、位姿图、原始帧检查与融合全部重算，不使用旧缓存、旧站位姿或旧地图。每个包使用实际完整静态时段。默认 `BACKEND=cpu`，启动脚本仍使用16个配准进程；直接调用 Python 建图入口的原默认仍为1进程。

两个启动脚本的导入阶段默认 `IMPORT_WORKERS=2`，按录包并行处理；CPU/GPU 后端都适用，与 `REGISTRATION_WORKERS` 独立。GPU 配准仍要求1进程，不限制导入只能1进程。可用 `IMPORT_WORKERS=1` 回到串行，或明确指定其他正整数；并行度越大，CPU、内存和磁盘负载通常也越大。直接调用 Python 入口时默认仍为 `--import-workers 1`，需要并行则显式加 `--import-workers 2`。实际配置写入 `build_report.json` 的 `parameters.import_workers` 及导入命令。当前运行不会被这些新默认值改变；本次仅准备代码和命令，未重启或重新启动建图。

run04 只要与其他批次有足够重叠和可靠连接即可参与；仍要求至少两个session提供静态支持。因此仅在 run04 里看到、其他三批未覆盖的区域可能被过滤，或在覆盖率检查中失败。这不是把补采强制解释成完整闭环。

## 4. 切换 CPU / GPU 后端

`BACKEND=gpu` 启用已修复 NaN 的 GPU GICP、精配准点云的 GPU 法向、FP64 可观测性近邻、原始帧射线掩码，以及最终表面可见性检查中的角度掩码。粗点云法向、FPFH、粗候选、FGR、RANSAC 和表面三角形高度判定仍由 CPU 执行，以保持全局候选生成的原有行为。真实高差、遮挡和原验收门槛不因此改变；它不是所有阶段均在 GPU 上运行。

先检查选项展开，不启动建图：

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
BACKEND=gpu GPU_CACHE_TARGETS=4 IMPORT_WORKERS=2 \
  bash "$PROJECT/scripts/build_selected_four_runs.sh" --print-command \
  /data/HD_Map_Generation_Stop_Go_Results/check_selected_four_runs_gpu
```

应看到 `--backend gpu --gpu-cache-targets 4 --registration-workers 1 --import-workers 2`。`GPU_CACHE_TARGETS` 是正整数缓存数量参数，默认4，不是显存字节上限。首版 GPU 模式固定要求单配准进程，避免多个进程各自分配显存缓存；显式设置 `REGISTRATION_WORKERS=16` 会报错。CPU 模式用 `BACKEND=cpu`，仍默认16，可用该环境变量明确覆盖。

实际 GPU 启动在导入点云之前运行 `mapping_backend.py --check-gpu`，检查修复版 Cupoch runtime、CUDA、射线与严格法向共享库；缺少依赖或检查失败会明确停止，日志在 `$OUT/logs/gpu_preflight.log`，不会静默切回 CPU。`--print-command` 仅展开命令及检查数据清单，不执行 GPU 预检，也不证明 GPU 环境可用。

以下仅提供手动启动命令，本次没有执行。**GPU 单进程尚未证明比 CPU 16进程整套建图更快**；组件加速比不能直接当作整套建图加速比。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
RUN_ID=four_runs_gpu_$(date +%Y%m%d_%H%M%S)
OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID

systemd-run --user --unit="$UNIT" \
  --setenv=BACKEND=gpu --setenv=GPU_CACHE_TARGETS=4 \
  --setenv=IMPORT_WORKERS=2 --setenv=COARSE_WORKERS=0 \
  --setenv=REGISTRATION_WORKERS=1 \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G \
  --property=MemorySwapMax=8G \
  /bin/bash "$PROJECT/scripts/build_selected_four_runs.sh" "$OUT" &&
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_FOUR_RUNS_BUILD.env"
```

直接调用 `tools/stop_go/build_vehicle_map.py` 时，附加 `--backend gpu --gpu-cache-targets 4 --registration-workers 1`；后端与缓存设置会传给配准入口，并写入 `build_report.json` 的 `parameters` 和 `validation_backend`。默认不附加选项或指定 `--backend cpu` 仍走 CPU。GPU 运行要求当前项目的 CUDA 库和对应源码/版本绑定一致；启动脚本按 `source_snapshot.json` 的实际文件清单校验，并非固定45个模块。编译或修改源码后应由项目维护流程重新生成 snapshot 和项目校验清单，不能跳过校验或继续使用旧的 `.so` 哈希。`build_report.json` 同时记录本地 Python、CUDA 源码、共享库和构建脚本的 SHA-256。

## 5. 查看进度与结果

```bash
source /home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized/LAST_FOUR_RUNS_BUILD.env
journalctl --user -u "$UNIT" -f
```

按 Ctrl+C 只退出日志查看。其他检查命令：

```bash
systemctl --user status "$UNIT" --no-pager
tail -F "$OUT/logs/import.log" "$OUT/logs/registration.log" "$OUT/logs/fusion.log"
cat "$OUT/build_report.json"
```

尚未进入的阶段没有对应日志。成功时总报告 `status=candidate_map_complete`、`stage=complete`；最终文件：

```text
$OUT/registration/station_poses.csv
$OUT/maps/archive_map.pcd
$OUT/maps/static_map.pcd
$OUT/maps/ndt_map_0.15m.pcd
$OUT/maps/map_report.json
```

输出仍是候选地图，独立精度及实车动态定位验收需要另外进行。
