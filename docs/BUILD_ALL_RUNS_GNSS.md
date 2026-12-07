# 按圈选择实采数据与GNSS建图

入口 `scripts/build_all_runs.sh` 默认读取可编辑配置 `config/build_runs.json`，选择 `/data/HD_Map_Generation_Stop_Go_Data` 下的圈号。本次配置为：

```json
{"runs": ["run01", "run02_01", "run03_01", "run04", "run05_rtk"]}
```

以后直接修改该文件的 `runs` 列表即可。只扫描选中目录，保留每圈原站号；需要GNSS关联时显式包含带GNSS的run05_rtk。配置不参与源码哈希校验，启动时会把实际选择冻结到输入清单与binding文件。

命令环境中的 `RUNS="run01 run02_01 ..."` 可临时覆盖配置（在下面 `/usr/bin/env` 后添加）；未设置时使用配置。空列表、空字符串、重复、拼错及路径均报错，配置缺失/损坏也不会自动转为全量。确需全部数据时，可明确把配置改为 `{"runs": null}`。

## 启动（用户自行执行）

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
RUN_ID=campus_selected_pipeline_gnss_$(date +%Y%m%d_%H%M%S)
OUT=/data/HD_Map_Generation_Stop_Go_Results/$RUN_ID
UNIT=hdmap-$RUN_ID
systemd-run --user --unit="$UNIT" \
  --property=Restart=no --property=RuntimeMaxSec=infinity \
  --property=MemoryHigh=52G --property=MemoryMax=56G --property=MemorySwapMax=8G \
  /usr/bin/env BACKEND=gpu REGISTRATION_WORKERS=1 COARSE_WORKERS=2 \
  IMPORT_WORKERS=4 GPU_CACHE_TARGETS=4 NUMEXPR_NUM_THREADS=1 \
  /bin/bash "$PROJECT/scripts/build_all_runs.sh" "$OUT" &&
printf 'OUT=%q\nUNIT=%q\n' "$OUT" "$UNIT" > "$PROJECT/LAST_ALL_RUNS_BUILD.env"
```

上述命令启用已验证的流水线：2个CPU粗配准生产进程与1个GPU精配准进程重叠执行，4个进程并行导入。脚本默认仍为COARSE_WORKERS=0，命令显式设为2。CPU方式设置BACKEND=cpu、REGISTRATION_WORKERS=16、COARSE_WORKERS=0；GPU串行方式设置BACKEND=gpu、REGISTRATION_WORKERS=1、COARSE_WORKERS=0。输出目录必须是新目录，脚本拒绝覆盖已有结果。遇到损坏、未编目存储或质量失败会停止并报告，不自动删除原始包。有效导入后仍执行全内容重复检查，metadata盘点不等于内容去重。

```bash
source /home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized/LAST_ALL_RUNS_BUILD.env
journalctl --user -u "$UNIT" -f
# Ctrl+C只退出日志查看
systemctl --user status "$UNIT" --no-pager
cat "$OUT/build_report.json"
```

本次同步的6个配准运行模块与2026-11-22通过实采验证的Next副本逐字节一致。流水线逐方法重置随机种子，与串行默认种子规则不同；使用新输出目录，不混用旧配准检查点。32对双轮速度和独立5对正式配置切换检查见 [PERFORMANCE_UPDATE.md](PERFORMANCE_UPDATE.md)。这不代表全图速度或绝对精度保证。

## 地理关联与精度含义

配准、原始帧可见性和融合质量检查保持原门槛。可靠GNSS站间距离也用于标记疑似采集断点；完成几何地图后再进行独立刚性关联，不作为姿态先验，也不会拉伸地图或压平道路高差。没有GNSS的旧批次仍正常参加点云建图。

GNSS仅提取每站最终保留静态时段内的有效固定解，并匹配原始GGA、质量消息与NavSatFix。使用bag接收时间关联，雷达自身时间不是UTC；这不是硬件时间同步。run05_rtk全部1131条GNSS为固定解；7包存在接收空隙，35帧稀疏几何检查未发现明显整体运动，72/91局部结构差异仍留给正式质量门禁。

坐标基准由用户确认为WGS84。天线相对雷达的杆臂使用用户估计值`[-2.0,-0.5,-0.2]`米，坐标轴为原生雷达轴；精度未知并保留在报告中。原始椭球高参与三维关联，不把对向道路高差归零。

地理变换由拟合站求解，约20%的站点独立留出，只验证而不参与拟合、原点和异常剔除。默认水平RMSE不超过0.15米、最大0.5米；垂直RMSE不超过0.30米、最大0.75米。通过仅代表这些检查站的关联符合门槛，不代表地图发布、未覆盖道路或车辆中心达到厘米级精度。初始杆臂误差可能被整体平移部分吸收，不能用小残差反证杆臂精确。

成功地理关联后总报告为`georeferenced_candidate_map_complete`，输出`georeference.json`含双向map/ENU变换及地图/位姿/锚点SHA。未知杆臂产生`candidate_map_complete_georeference_pending`；几何完成但地理不合格产生georeference阶段失败，既有点云结果保留。均不得把未通过的变换用于在线显示。

## 后续修正杆臂，不重建点云

测量雷达原点到GNSS定位天线相位中心的向量，单位米，按雷达轴替换X/Y/Z：

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 "$PROJECT/tools/stop_go/finish_vehicle_georeference.py" \
  "$OUT" --lever-arm X Y Z
```

该命令重新验证地图与输入身份，只生成新的地理变换和检查报告；失败不会覆盖已通过的地理结果。新结果路径从`build_report.json`的`georeference.path`读取。

## 在RViz显示地图和实时GNSS天线位置

仅在地理关联通过后运行。继续使用独立GNSS接收服务和相同ROS_DOMAIN_ID/RMW，以下每个终端先source Humble。

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=0
# 终端一：仅显示点云；为显示性能最多均匀抽取200万点，不改地图文件
/usr/bin/python3 "$PROJECT/tools/stop_go/publish_pcd_map.py" --map "$OUT/maps/static_map.pcd"
# 终端二：关联文件路径替换为build_report.json中的georeference.path
/usr/bin/python3 "$PROJECT/tools/stop_go/gnss_map_marker.py" --georeference "$OUT/georeference.json"
# 终端三
rviz2
```

RViz Fixed Frame设置map；添加PointCloud2话题`/campus_map`，Durability设置Transient Local；添加Marker话题`/gnss/map_marker`。球体显示GNSS天线位置，不代表车辆中心或朝向；无有效固定解或超过3秒断流时删除标记。更换地图或地理文件后必须重启显示节点，启动时检查三份输入SHA。

## 自动识别采集段

上述入口默认启用自动分段，CPU/GPU共用同一逻辑。详见 [CAPTURE_SEGMENTS.md](CAPTURE_SEGMENTS.md)。生成 `capture_segments.json`，配准目录生成 `capture_segments_geometry.json`。疑似断点不会删除站点，跨段匹配仍通过完整几何与原始帧检查；段号不会增加圈次票数。

已移出的原包及备份位置见 [DATA_EXCLUSIONS.md](DATA_EXCLUSIONS.md)。入口每次仅对选中圈号重新扫描生成清单，不使用仍包含被移出包的历史冻结清单。
