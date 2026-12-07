# 连续采集段、疑似断点与补采

全量入口 `scripts/build_all_runs.sh` 默认启用 `--auto-capture-segments`，CPU、GPU相同。不需要手工拆 run，也不要求每圈闭合。此次代码更新未启动建图。

## 数据流与判断

`build_vehicle_map.py` → 逐包导入及静态时段筛选 → 可选GNSS固定解提取 → `capture_segments.py` → `register_stations.py` → 融合 → 可选地理关联。

- 使用导入清单的原始站点顺序，比较最终保留点云的bag接收时间，不使用雷达自身时间或站名推算位置。
- 相邻站间隔至少300秒作为暂停线索；存在可靠GNSS大跳作为疑似断点。跳变阈值为40米与4倍典型间距的较大值；典型间距只取不超过40米的正距离，至少3个有效普通间隔才估计，避免补采大跳反过来抬高阈值。
- 缺GNSS、时间缺失或倒退、局部配准失败均为证据不足。近距离GNSS不能证明点云重叠。同位置附近（5米内）长暂停保留暂停提示，暂分候选搜索段，不认定发生断路。
- 所有站点保留；`planning_segment_id` 是候选搜索分组，不是新增圈次、独立观测或最终车辆行驶历史。

`joint_registration.pair_schedule`：同段保留顺序和局部冗余候选；段间保留边界试配、每站双向描述子检索和均布锚点。跨圈原有检索保留，短补采段补充均布检索。候选去重且控制任务数量；候选仅待验证，不产生初始位姿或必选连接。`auto_connectivity` 的顺序邻站补边限定同段，可信图中的两跳补边仍可跨段。

## 几何确认与输出

- `<结果目录>/capture_segments.json`：全部站点、临时段号、相邻边界原因、时间差、可用GNSS距离和SHA绑定。
- `<结果目录>/registration/capture_segments_geometry.json`：配准启动后初始均为未知；全部最终图、残差、适用的原始帧可见性检查通过后，才标记被选边为 `confirmed_connected`。
- 有GNSS大跳但几何连通时同时保留冲突标记；失败或没有合格连接的站点保持未知，不自动删除，不假定零位移。
- 几何连通只说明观测可以可靠关联，不证明曾连续驾驶。没有GNSS且时间紧邻的异地补采可能无法提前识别，因此顺序候选仍必须通过几何门槛。

`capture_continuity_runtime.prepare` 重新计算并核对报告、点云SHA、原始包内容身份、实际保留时段及站点清单，结束前再次检查输入绑定。原 `session`、`station_id`、`physical_station_id` 不变；融合的独立圈次票数及精度门槛不变。逐对检查点绑定段号及报告SHA；更新代码或改变输入时不会冒用旧检查点。

## 单独预览已有导入结果（不建图）

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
# OUT 指向已有导入结果；PREVIEW 使用新文件，避免覆盖历史证据。
/usr/bin/python3 -B "$PROJECT/tools/stop_go/capture_segments.py" \
  --import-report "$OUT/stations/import_report.json" \
  --anchors "$OUT/gnss/anchors.json" \
  --output "$PREVIEW"
```

没有GNSS文件时省略 `--anchors`。已有输出无需重读全部原始包，检查导入点云及绑定即可。新建图沿用 `BUILD_ALL_RUNS_GNSS.md` 的命令，自动生成本次报告。直接调用配准脚本时可用 `--capture-segments <本次报告>`；支持joint模式。旧incremental方式须显式 `--no-auto-capture-segments`，不提供此次跨段搜索能力。
