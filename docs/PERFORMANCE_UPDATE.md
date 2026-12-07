# 已验证的CPU/GPU流水线同步（2026-11-22）

正式项目：`/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized`。
本次从已验证的`HD_Map_Generation_Stop_Go_Clean_Optimized_Next`逐字节同步6个运行模块和4个测试文件；没有启动全量建图。

## 改动范围

- `register_stations`：描述子按需准备，粗点云/法向/FPFH复用。
- `retrieval_similarity`、`joint_registration`：有界、有方向的相似度缓存，保留候选顺序；补充准备/检索日志。
- `coarse_pipeline`：交出当前结果前补充CPU任务，使粗配准与GPU精配准重叠；维持顺序、队列上限和自身进程清理。
- `registration_threads`：把显式单线程设置应用到Open3D TBB；CPU与流水线工作进程各限制为1线程。
- `checkpoint_collection`：记录实际线程和环境配置，防止错误复用旧检查点。

保留CPU方式；粗特征、GPU内核、验收门槛、图优化、融合和GNSS算法没有额外改动。

## 空闲GPU上的验证

32对唯一实采点云（35站），两轮新进程，第二轮反转模式顺序，统一逐方法随机种子。CPU两轮都确认16个实际工作进程、峰值16对同时计算。

| 模式 | 第一轮 | 第二轮 | 平均 |
|---|---:|---:|---:|
| CPU 16进程 | 663.433秒 | 619.665秒 | 641.549秒 |
| GPU单进程 | 317.389秒 | 317.063秒 | 317.226秒 |
| 2个CPU生产进程＋1个GPU进程 | 264.644秒 | 265.087秒 | 264.865秒 |

计时含冷准备、后端初始化、worker启动及队列清理。流水线比GPU单进程省时16.51%，比CPU16快2.42倍。CPU最慢一对在其他31对结束后仍独占尾部86–130秒；这些数字不是全图持续吞吐比。

6轮均22对接受、10对拒绝；7组对照全部通过。CPU/GPU接受位姿最大差1.875毫米、0.000630度；统一种子时GPU/流水线完整数值结果及各模式两轮重复结果完全一致。相对一致性不能证明地图绝对精度。

正式串行默认使用caller-rng-legacy；流水线使用pair-method-reset-v1。本次另外用5对原生配置验证切换：4接受、1原始射线拒绝，接受模式、验收门槛和射线结论全部通过，最大接受位姿差约0.00784毫米。5对的粗候选均发生变化，不能承诺全图候选或最终地图逐点一致；这5对未覆盖全部拒绝类型。

详细证据：`/home/cnne/codex/backend_comparison_20261122/comparison_result.json`，原始双轮结果在其`run_v1`目录，独立切换结果在`native_run_v1`目录。

## 运行方式

推荐显式配置：`BACKEND=gpu REGISTRATION_WORKERS=1 COARSE_WORKERS=2`。
CPU：`BACKEND=cpu REGISTRATION_WORKERS=16 COARSE_WORKERS=0`。
GPU串行：`BACKEND=gpu REGISTRATION_WORKERS=1 COARSE_WORKERS=0`。
脚本默认仍关闭流水线；完整后台命令、GNSS配置和进度查看见[BUILD_ALL_RUNS_GNSS.md](BUILD_ALL_RUNS_GNSS.md)。使用新目录，不混用旧源码/线程/种子规则的配准检查点。

## 按圈选择输入

本次另增加 `capture_run_selection.discover_selected_runs`，由入口读取可编辑config/build_runs.json圈号列表，RUNS环境白名单可临时覆盖。显式选择只检查这些目录；圈号、同时间戳自然排序、站号和物理站身份与全量中的对应记录一致。当前用户选择 `run01 run02_01 run03_01 run04 run05_rtk`。这部分仅改变输入选择，不改经过实采验证的6个配准模块。
