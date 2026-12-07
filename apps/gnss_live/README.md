# GNSS天线、轨迹与状态显示

本目录独立于建图代码，显示指定的已完成点云地图和实时GNSS天线位置。不会启动建图、改写PCD或修改正在运行的配准进程。

## 启动

`OUT`必须是你明确选择的结果目录。启动器读取该目录`build_report.json`中的`georeference.path`，因此支持后续杆臂修正产生的`georeference_attempts/.../georeference.json`。也可直接传入一个已通过验收的关联文件。

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
OUT=/data/HD_Map_Generation_Stop_Go_Results/你的结果目录

# 与GNSS接收服务使用同一ROS_DOMAIN_ID、RMW_IMPLEMENTATION和网络设置。
# 仅检查地图、地理关联及显示参数；不会启动ROS节点或RViz。
bash "$PROJECT/apps/gnss_live/start.sh" --check-only "$OUT"

# 检查通过后，启动地图、GNSS显示节点及预配置RViz。
bash "$PROJECT/apps/gnss_live/start.sh" "$OUT"
```

脚本自动加载ROS 2 Humble，并使用`/usr/bin/python3`。原GNSS接收服务必须已经发布`/gnss/fix`与`/gnss/quality`；本入口不启动或重启接收服务。所有显示子进程继承同一ROS环境。

本应用准备时，当前737包任务仍在配准；该结果须完成建图及地理关联验收后才能显示。缺少关联、关联未通过、关联与所选地图身份不一致、地图/站位姿/锚点SHA变化时都会停止，绝不自动寻找其他旧地图。首次校验需要读取地图做SHA检查，大地图可能需要等待。更换地图或关联文件后须停止并重新启动显示。

按Ctrl+C会清理本次启动的显示进程；关闭RViz也会结束这次显示会话。任一地图或GNSS显示节点退出，启动器会输出退出状态并清理本次其他显示进程，不影响建图或独立GNSS接收服务。

## 画面与状态

- 灰色点云是本地米制地图；显示最多抽样200万点，原始PCD不变。
- 球体是**GNSS天线位置**。它不是车辆中心，没有车辆朝向估计。
- 线段是本次启动后的有效固定解轨迹，使用`LINE_LIST`，没有姿态箭头。
- 文字标记显示定位状态、距最近有效定位的时间、卫星数与HDOP；结构化状态发布到`/gnss/map_status`，可用`ros2 topic echo /gnss/map_status`查看。

只有同接收时间戳的NavSatFix与有效RTK固定解质量消息匹配后，才显示当前位置并更新轨迹。尚未获得有效匹配时显示等待状态；质量不再合格或消息超过默认3秒未更新时，当前位置标记消失，状态显示失效/过期。历史轨迹保留，恢复后另起线段，不跨定位丢失区间连线；超过跳变阈值的位置也断开连线。

状态包括：WAITING（等待成对消息）、FIXED（可显示的RTK固定解）、FLOAT（RTK浮点解）、NO_FIX（没有可显示的固定解，可能仍有单点/普通差分定位）、INVALID（消息或坐标校验失败）、STALE（数据过期）。非FIXED状态只在最后位置附近显示“NO CURRENT POSITION”文字，不保留当前球体；历史线明确表示已走过的有效定位轨迹。定位年龄同时考虑消息接收时间戳和本节点到达时间，延迟消息不会得到额外3秒有效期。

轨迹只保存在内存，点数有上限；重启显示节点后清空。显示通过依赖已验收的刚性WGS84或CGCS2000关联（按地图文件声明选择椭球），但不代表车辆中心定位或厘米级地图精度；杆臂估计误差仍可能存在。

## 可调参数

运行`bash "$PROJECT/apps/gnss_live/start.sh" --help`查看参数。以下参数均可在命令中修改；没有额外的隐藏地图选择或自动建图开关。

| 参数 | 默认值 | 用途 |
|---|---:|---|
| `--stale-seconds` | 3 | 有效定位超时秒数 |
| `--maximum-trail-points` | 10000 | 内存中最多保留的轨迹点数 |
| `--minimum-spacing-m` | 0.2 | 轨迹点的最小采样间距 |
| `--jump-threshold-m` | 20 | 大于此距离时断开轨迹线段 |
| `--trail-hz` | 2 | 轨迹发布频率 |
| `--maximum-map-points` | 2000000 | 点云显示抽样上限 |
| `--fix-topic` | `/gnss/fix` | GNSS位置输入话题 |
| `--quality-topic` | `/gnss/quality` | GNSS质量JSON输入话题 |
| `--no-rviz` | 关闭 | 仅启动发布节点，不打开RViz |
| `--check-only` | 关闭 | 仅做检查，不启动ROS |

例如：

```bash
bash "$PROJECT/apps/gnss_live/start.sh" \
  --maximum-trail-points 5000 --minimum-spacing-m 0.3 --jump-threshold-m 15 \
  --no-rviz "$OUT"
```

输出话题固定，以保证所附RViz配置一致：

| 话题 | 类型 |
|---|---|
| `/campus_map` | `sensor_msgs/PointCloud2` |
| `/gnss/map_marker` | `visualization_msgs/Marker`，球体 |
| `/gnss/map_trail` | `visualization_msgs/Marker`，LINE_LIST轨迹 |
| `/gnss/map_status_text` | `visualization_msgs/Marker`，面向相机的文字 |
| `/gnss/map_status` | `std_msgs/String`，JSON状态 |

RViz固定坐标系为`map`。点云和三个Marker均使用Reliable、Transient Local、队列深度1，后打开RViz也能接收最近画面。可直接编辑本目录`gnss_live.rviz`调整点云颜色、点大小和初始视角；不要改变固定坐标系及话题QoS，除非你也同步调整发布端。

## 不启动ROS的验证

```bash
/usr/bin/python3 -B -m unittest discover -s "$PROJECT/apps/gnss_live/tests" -v
```

启动器测试使用临时模拟进程和轻量文件，不访问真实bag、不运行GPU或建图。

## RViz手动配置

自动启动已经加载`gnss_live.rviz`。若使用已有RViz，在Global Options将Fixed Frame设为`map`，添加一个PointCloud2和三个Marker，话题按上表设置；四个显示项均设Reliability=Reliable、Durability=Transient Local、History=Keep Last、Depth=1。轨迹的显示类型是Marker，不是Path。

用鼠标滚轮缩放、拖动平移视角；选中画面中的天线球体后按F聚焦。状态文字位于当前位置或最后有效位置上方，尚无定位时放在地图原点。应用不会发布车辆姿态或跟随相机的TF。

本版只接受当前实时接收时间戳，不开启`use_sim_time`。直接回放旧录包的历史时间戳会被当作过期数据；它不是离线轨迹回放器。

## 验证范围

单元测试覆盖匹配、失效、时钟、轨迹分段/上限、绑定检查和启动清理；隔离ROS域197上的合成数据测试实际验证地图发布、坐标转换、浮点解/超时删点、断段、状态消息和晚订阅QoS。该测试未连接真实定位盒，也没有对尚未完成的737包地图作实车定位精度验收。

地图与实时GNSS必须使用同一基准及参考历元；显示程序不执行WGS84与CGCS2000物理基准转换。
CGCS2000地图必须含 `datum_reference_epoch: 2000.0` 和 `datum_source` 来源证据。
启动时选择该地图，即声明输入经纬高采用地图中记载的基准；更改接收机差分服务后须先核实基准。
千寻端口8003对应CGCS2000、参考历元2000.0，见[千寻官方说明](https://help.qxwz.com/400015)。

可显式传入 `--input-datum CGCS2000 --input-reference-epoch 2000.0`；与地图声明不一致会在启动前拒绝。
未传入时沿用所选地图基准，检查输出和启动日志会明确记录此声明。NavSatFix不携带datum，不能由消息本身自动识别差分服务变化。
