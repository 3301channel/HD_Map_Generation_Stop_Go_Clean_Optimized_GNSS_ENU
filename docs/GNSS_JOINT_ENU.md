# GNSS 联合位姿优化与 ENU 点云地图

本次更新基于上传的完整 `HD_Map_Generation_Stop_Go_Clean_Optimized_Chat(1).zip`，为已经完成的园区几何地图增加一个独立入口。输入是原有成功构建报告和使用实测杆臂生成的地理关联结果；输出是重新优化、重新验收、重新融合的 ENU 点云地图。原有纯 LiDAR 建图入口和未启用 GNSS 时的优化器行为保留。

## 1. 最终地图采用什么坐标系

所有新导出的 `station_poses.csv`、`archive_map.pcd`、`static_map.pcd` 和 `ndt_map_0.15m.pcd` 都使用 ENU 坐标：X 向东、Y 向北、Z 向上，单位为米。ROS 中仍可将该地图坐标系命名为 `map`，因此保留 `map_frame: map`；`map` 是坐标系名称，ENU 描述其坐标轴方向，两者不冲突。

此次上传的关联文件定义了以下参考：

| 参数 | 值 |
|---|---|
| 大地基准 | CGCS2000 |
| 椭球 | CGCS2000 |
| 原点纬度 | 30.40778372175° |
| 原点经度 | 114.26079750533333° |
| 原点椭球高 | 16.652899999171495 m |
| 杆臂 | `[-2.046, -0.365, 0.03]` m |
| 原始站点数 | 890 |
| GNSS 拟合站 / 检查站 | 199 / 50 |

ENU 原点固定为上述参考，求解时不会重新选择原点。地图 Z 是相对于这个切平面原点的 Up 分量；它不是每个点的绝对椭球高，也不是直接将所有点的高程减去一个常数。地图中可以存在负 Z，不会自动把最低点平移为零，也不会将道路压平。

内部优化使用局部站点位姿 `T_i` 和一个共同的局部地图到 ENU 变换 `G`。原局部参考站完整固定，避免内部参数冗余。导出时使用 `T_i_ENU = G @ T_i`，再从各站原始点云重新融合。于是最终 ENU 地图的 `T_enu_from_map` 和 `T_map_from_enu` 都是单位矩阵。

`optimized_local_to_enu.json` 中保存的非单位矩阵作用于**已经联合优化的局部站点位姿**。各站相对位姿发生变化后，不能用它对旧的整张 PCD 只做一次刚体变换来代替重新融合。

## 2. 使用这次园区数据直接运行

将交付压缩包解压到 `/home/cnne/workplace/`，得到新的项目目录 `HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU`。完整包包含原项目代码、GPU 运行库和本次新增文件。以下命令使用你已完成的 890 站构建和最新实测杆臂关联结果。

```bash
JOINT_PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized_GNSS_ENU

JOINT_SOURCE=/data/HD_Map_Generation_Stop_Go_Results/campus_graph_uniform_recovery_run06_20261126_071404

JOINT_REFERENCE="$JOINT_SOURCE/georeference_measured_20261126_233152/georeference.json"

JOINT_OUT="/data/HD_Map_Generation_Stop_Go_Results/campus_gnss_joint_enu_geometry_backoff_$(date +%Y%m%d_%H%M%S)"

JOINT_ARGS=(
  --source-build-report "$JOINT_SOURCE/build_report.json"
  --reference-georeference "$JOINT_REFERENCE"
  --output-dir "$JOINT_OUT"
  --lever-arm -2.046 -0.365 0.03
  --gnss-weight 1.0
  --gnss-weight-policy geometry-backoff
  --gnss-maximum-weight-attempts 4
  --gnss-horizontal-sigma 0.05
  --gnss-vertical-sigma 0.15
)

bash "$JOINT_PROJECT/scripts/build_gnss_joint_map.sh" \
  "${JOINT_ARGS[@]}" --preflight
```

`--preflight` 只读取和校验输入，核对原始测量、站点身份、GNSS 名单、原点与摘要，不生成结果目录，也不启动位姿优化或地图融合。它会读取已有 PCD 以校验摘要，大地图预检可能需要一些时间。预检通过后运行：

```bash
bash "$JOINT_PROJECT/scripts/build_gnss_joint_map.sh" \
  "${JOINT_ARGS[@]}"

JOINT_EXIT_CODE=$?
printf '\n退出码：%s\n结果目录：%s\n' "$JOINT_EXIT_CODE" "$JOINT_OUT"
```

输出目录由程序创建，请给一个尚不存在、位于原构建目录之外的新路径。`JOINT_OUT` 已采用这种安排。本命令显式启用 `geometry-backoff`，最多按 `1.0 → 0.5 → 0.25 → 0.125` 尝试；不指定策略时默认仍为 `fixed`，只求解给定权重一次。回退只依据原有全位姿配准边的门槛选择第一份通过的解，后续的固定表面检查、GNSS 检查站和原始射线验收均不会触发新的权重尝试。

启动脚本加载本机 ROS 2 Humble（若存在），使用 `/usr/bin/python3`，并配置 CPU 线程环境；最终可见性验证继承原构建的后端和参数，当前园区源构建使用 GPU/CUDA 验证。新入口不执行 GICP 点对测量。

### 后台运行

```bash
nohup bash "$JOINT_PROJECT/scripts/build_gnss_joint_map.sh" \
  "${JOINT_ARGS[@]}" > "${JOINT_OUT}.log" 2>&1 &

JOINT_PID=$!
printf 'PID：%s\n日志：%s\n结果目录：%s\n' \
  "$JOINT_PID" "${JOINT_OUT}.log" "$JOINT_OUT"

tail -f "${JOINT_OUT}.log"
```

日志位于结果目录的同级，避免为了创建日志提前创建结果目录。`tail -f` 可用 Ctrl+C 退出查看，后台任务继续运行。

### 断点恢复

保留原来的 `JOINT_ARGS` 和结果路径，使用完全相同的输入、源码、参数和线程环境：

```bash
bash "$JOINT_PROJECT/scripts/build_gnss_joint_map.sh" \
  "${JOINT_ARGS[@]}" --resume
```

恢复会校验已完成阶段的输出以及输入摘要，复用已经完成的阶段。失败阶段会在新 attempt 目录中重做。权重策略、起始权重、最大尝试次数、其他参数或代码变化时，必须创建新的结果目录，不应修改旧运行状态或旧缓存策略文件。内部的权重尝试属于一次 registration 阶段；被中断后会在新的 registration attempt 中重新按冻结序列执行，不接管旧诊断文件继续数值求解。

已失败的 `/data/HD_Map_Generation_Stop_Go_Results/campus_gnss_joint_enu_20261127_005109` 应保留。安装此更新并启用回退后，使用本节新的 `JOINT_OUT`，不向该失败目录添加 `--resume`。新的 `--source-build-report` 仍指向原先成功的 890 站几何构建。

## 3. 需要保留的输入

新入口从原成功 `build_report.json` 找到相关文件，不要求再次输入 anchors 的路径。它实际需要原服务器上的以下资料：

- 原成功的 `registration_report.json`、`station_poses.csv` 和 `registration_edges.csv`。
- 注册报告中通过 SHA256 绑定的 `joint_candidates.json`。它保存了原始候选变换、信息矩阵、点对质量和当时的完整有效参数。
- 每个 session 的 `station_clouds.json`、每站点云、原始帧可见性证据及其校验信息。
- GNSS `anchors.json`、GNSS 配置、导入报告、捕获分段报告和原融合报告。
- 原构建报告所绑定的 PCD，以及显式选择的最新实测杆臂 `georeference.json`。

原始构建报告中仍指向旧杆臂的地理关联结果，因此本入口通过 `--reference-georeference` 明确选择 `georeference_measured_20261126_233152/georeference.json`。它核验这份新参考与原始 poses、anchors、static_map 的 SHA256 一致；不会误用旧杆臂 `[-2.1, -0.32, -0.2]` 的统计。

程序使用原始配准边的实际测量和信息矩阵，并通过 `build_report → registration_report → joint_candidates` 的摘要链验证这些测量。随后核对原始优化器回执的边顺序、端点和最终残差。历史版本未单独绑定边 CSV 的摘要，因此如果不同候选在旧回执中不可区分，新入口会停止并报告测量身份不明确。它不会从最终位姿反推出“测量边”，也不会重新挑选一个有利于 GNSS 的候选。

原缓存兼容性策略和历史运行状态维持原文件内容。本次独立入口消费已经完成的原始几何测量；原有测量、可见性和融合源文件仍须与成功构建中记录的摘要一致，现有数值模块只允许本次 `pose_graph_optimizer.py` 的显式扩展。

## 4. 联合优化模型

每个站点 `T_i = [R_i, t_i]` 表示 LiDAR 坐标到内部局部地图坐标的变换。实测杆臂 `l` 表示从 LiDAR 原点指向 GNSS 定位天线相位中心的向量，分量在 LiDAR 坐标轴中表达。

天线在内部地图中的位置为 `R_i @ l + t_i`。对应 GNSS 因子为：

```text
r_i = R_G @ (R_i @ l + t_i) + t_G - g_i_ENU
```

这里 `g_i_ENU` 来自站点 GNSS 经纬度及椭球高在固定 CGCS2000 原点下的转换。一个 GNSS 位置因子提供三个位置分量，不提供完整姿态，不将 GNSS 航向、IMU 或车辆里程计虚构为约束。

联合求解变量为除首站之外的全部站点六自由度位姿，以及共同的六自由度 `G`。杆臂固定为测量值；不拟合尺度，不同时重新标定杆臂。GNSS 因子考虑完整旋转，所以改变杆臂 Z 或车辆俯仰/横滚时会正确影响天线预测位置。

原有相对配准边、信息矩阵、边的不确定性系数以及原始几何阈值保留。若原成功图实际使用了方向性稳定结构因子，新流程读取其已绑定的原始因子文件和参考位姿，继续使用原本的固定对应和条件验收。

### 权重与鲁棒性

原工程中的 LiDAR 信息由多个相关点累加，不能简单认为它与 GNSS 接收机协方差已在同一个统计尺度。新实现采用明确记录的经验归一化：在初始站点位姿和初始 `G` 下，将归一化后的 LiDAR 平移信息转到 ENU，对每个 GNSS 白化方向取典型边的方向曲率，以 `0.05 m` 为参考噪声尺度，再乘以 `sqrt(gnss_weight)`。这些权重在一次求解中固定。

GNSS 对应每站一个位置因子，不按静止期间包含多少条原始 GNSS 消息重复计权。水平、垂直噪声可分别设置；若 anchors 明确提供 ENU 协方差，则核验其有限、对称、正定，并施加指定噪声下限。协方差缺失时默认水平 `0.05 m`、垂直 `0.15 m` 是建模下限，不能解释成接收机已测得的绝对精度。

原 LiDAR 项保持原标量 soft-L1 处理；GNSS 项在各白化分量 `2.5 sigma` 附近进入鲁棒区间，其阈值独立于原 LiDAR `robust_loss_scale`。这是逐分量鲁棒处理，不是对整个三维残差范数做旋转不变的块损失。完整权重、原始米制残差和求解记录保存在 `optimizer_diagnostics.json`。

默认 `--gnss-weight 1.0` 是起始建模权重，不能据此保证原有几何边均可通过。`--gnss-weight-policy fixed` 是默认策略，只求解这一个权重。更大权重意味着更倾向 GNSS 位置，并不保证整体地图更准确。

显式选择 `--gnss-weight-policy geometry-backoff` 后，程序按固定比例 `0.5` 逐档降低起始权重。`--gnss-maximum-weight-attempts` 必须为 `1` 至 `4`，默认 `4`；起始权重为 `1.0` 时，完整序列为 `1.0、0.5、0.25、0.125`。它不会尝试零权重，不会删除 GNSS 因子、配准边或站点，不会放宽原门槛。

每档都从同一原始站点位姿和 fit-only 初始 `G` 开始，使用同一训练共识、杆臂、噪声假设、表面训练因子和原始测量。只有原有全位姿配准边的平移/旋转门槛用于选择权重：第一档通过后就停止搜索。已有表面约束的固定留出对应、GNSS 检查站、原始射线验证和完整融合只对选定解验收一次，其中任一环节失败都不再回退。不会用 50 个检查站的误差挑选权重。

所有档位都不通过原有边门槛时，构建明确失败并保存诊断，不生成正式成功位姿或新 PCD。回退也不能保证选定解通过后续验收，或保证绝对 GNSS 精度优于原图。报告同时保存请求权重和实际使用权重；原始几何信息及其验收标准不因选择过程改变。

### 已遇到的几何超限如何排查

旧版运行报告了 `original edge 354<-704: 0.306244 m`，超过原最大平移门槛 `0.30 m` 共 `6.244 mm`。这表示当次数值求解已经收敛，但结果未通过原配准边的几何验收。原检查遇到首条超限边即停止，因此不能据该日志断定只有这一条超限，也不能断定它是最大误差。

原失败目录中的 `stages/registration/attempt_000/registration/optimizer_diagnostics.json` 已在此门槛之前保存；其中 `diagnostics.final_edge_residuals` 包含全部边及最大误差。该次失败尚未进入 GNSS 检查站验收或融合，没有新的最终 PCD。以下只读命令可列出原始回执中超过原门槛的边：

```bash
JOINT_FAILED=/data/HD_Map_Generation_Stop_Go_Results/campus_gnss_joint_enu_20261127_005109

/usr/bin/python3 -B - "$JOINT_FAILED" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
state = json.loads((root / 'gnss_joint_state.json').read_text())
source = json.loads(pathlib.Path(state['request']['source_build_report']).read_text())
original = json.loads(pathlib.Path(source['registration_report']).read_text())
limits = original['thresholds']
translation_limit = limits['maximum_post_translation_m']
rotation_limit = limits['maximum_post_rotation_deg']
phase = state['stages']['registration']
attempt = pathlib.Path(phase['attempts'][-1]) / 'registration'
diagnostics = json.loads((attempt / 'optimizer_diagnostics.json').read_text())
edges = diagnostics['diagnostics']['final_edge_residuals']
failed = [r for r in edges['edges'] if r['translation_m'] > translation_limit
          or r['rotation_deg'] > rotation_limit]
print('原门槛：', translation_limit, 'm；', rotation_limit, 'deg')
print('超限边数：', len(failed))
print('最大平移/旋转：', edges['max_translation_m'], edges['max_rotation_deg'])
for row in sorted(failed, key=lambda r: r['translation_m'], reverse=True)[:20]:
    print(row)
PY
```

新版将每档诊断保存到 `optimizer_diagnostics_attempt_01.json` 等文件，并写入 `gnss_joint_weight_selection.json`，便于判断哪一档通过、哪些边仍超限。修复依靠在原门槛内寻找权重，不能把 `0.30 m` 改大来获得成功状态。

## 5. 检查站隔离与验收

程序固定上传参考中的全部 199 个 fit 站和 50 个 check 站身份，不因杆臂、优化后位姿或残差重新抽样。初始化 `G`、鲁棒共识、训练异常点判定及所有 GNSS 优化因子只使用 fit 站。原点固定；检查站的 GNSS 坐标不参与这些步骤。检查站对应的 LiDAR 位姿仍参与正常几何图优化。

训练共识在求解前确定，最终评估不再剔除新异常点。50 个检查站全部保留。报告同时提供训练共识统计、全部训练站统计和检查站统计。训练异常点允许比例继承原参考上限，并保留全部被排除站点名单。

原构建曾将 GNSS 用于候选分段/检索，因此这些检查点的隔离范围是**本次 GNSS 初始化、联合求解与评估**。它们不是对整个历史建图链完全未知的最终外部控制点。进一步反复调参会消耗这组检查站的验证价值；绝对地图精度应使用新的独立控制点判断。

固定权重模式只执行一档求解。几何回退模式仅在原有全位姿相对边门槛上选定一档；之后检查已有方向性表面约束的固定留出对应、实际导出 ENU 位姿的 GNSS 误差、原始帧可见性及完整地图融合质量，不因这些后续结果再尝试权重。任何最终验收失败都不会获得完整成功地图状态，也不会通过删站、删坏边或提高阈值修复报告。

这次参考继承的 GNSS 门槛为：

| 指标 | 上限 |
|---|---:|
| 水平 RMSE | 0.30 m |
| 水平最大误差 | 0.50 m |
| 垂直 RMSE | 0.30 m |
| 垂直最大误差 | 0.75 m |

以上均检查 fit 共识与完整 check 集。现有几何边最大平移 `0.30 m`、最大旋转 `1.50°` 也继续继承。最终 GNSS 统计直接来自导出 CSV 中的 ENU 位姿和单位变换，不再额外对齐。通过既定门槛表示当前候选地图通过这些检查，不等于已完成在线定位或独立测绘验收。

## 6. 输出与如何查看

输出根目录包含 `build_report.json` 和 `gnss_joint_state.json`。最终路径以成功 `build_report.json` 为准；失败恢复后的成功 attempt 编号可能增加。

| 产物 | 含义 |
|---|---|
| `stages/registration/attempt_000/registration/station_poses.csv` | 最终 ENU 站点位姿，融合实际消费它 |
| 同目录 `station_poses_local.csv` | 内部局部位姿，首站保持原值，供审计 |
| 同目录 `optimized_local_to_enu.json` | 联合求解的局部到 ENU 变换及适用范围 |
| 同目录 `registration_edges.csv` | 原测量保持不变，更新最后误差 |
| 同目录 `gnss_joint_context.json` | 固定名单、原点、训练因子、噪声假设、初始化记录 |
| 同目录 `gnss_joint_weight_selection.json` | 冻结权重序列、各档原始边验收、选定权重及检查站未用于选择的声明 |
| 同目录 `optimizer_diagnostics_attempt_01.json` 等 | 按一基两位编号保存每档求解诊断，后续档位只在需要时存在 |
| 同目录 `optimizer_diagnostics.json` | 选定档的求解状态、权重、训练及几何残差；失败时保留最后完成档的诊断 |
| 同目录 `gnss_joint_evaluation.json` | 按最终导出位姿计算的固定变换统计 |
| `stages/fusion/attempt_000/maps/static_map.pcd` | ENU 静态点云地图 |
| 同目录 `archive_map.pcd` | ENU 归档点云地图 |
| 同目录 `ndt_map_0.15m.pcd` | ENU NDT 点云地图；名称跟随原融合参数 |
| 同目录 `map_report.json` | 新位姿摘要、ENU 说明与融合验收结果 |
| `stages/georeference/attempt_000/georeference.json` | 绑定新地图与新位姿的最终地理关系，双向变换为单位矩阵 |
| 同目录 `map_coordinate_info.yaml` | ENU 原点、基准、坐标轴、椭球高定义及新 PCD/poses 摘要 |

`map_report_fusion_original.json` 保留未更改融合程序的原始回执；该旧程序的坐标描述是固定文案，新入口据实际消费的 ENU 位姿补充正确描述到新 `map_report.json`，同时更新新输出的校验和。点云坐标不在融合后再次修改。

查看成功状态和对比统计：

```bash
/usr/bin/python3 -B - "$JOINT_OUT" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
report = json.loads((root / 'build_report.json').read_text())
print('状态：', report['status'])
print('阶段：', report['stage'])
print('坐标系：', report['coordinate_frame'])
joint = report.get('gnss_joint', {})
print('请求权重 / 实际权重：', joint.get('requested_gnss_weight'), joint.get('gnss_weight'))
print('权重选择回执：', joint.get('weight_selection'))
if report['stage'] != 'complete':
    print('错误：', report.get('error', '查看阶段日志'))
    raise SystemExit(1)
geo = json.loads(pathlib.Path(report['georeference']['path']).read_text())
ref = json.loads(pathlib.Path(report['reference_georeference']['path']).read_text())
for role in ('fit', 'check'):
    print('\n', role, '：优化前 -> 优化后')
    for metric in ('horizontal_rmse_m', 'horizontal_max_m', 'vertical_rmse_m', 'vertical_max_m'):
        print(metric, ref[role+'_statistics'][metric], '->', geo[role+'_statistics'][metric])
print('\n静态地图：', report['files']['static_map'])
print('坐标说明：', report['map_coordinate_info']['path'])
print('ENU到地图矩阵：', geo['T_map_from_enu'])
PY
```

现有最新参考的检查水平 RMSE 为 `0.25634063738129625 m`、水平最大误差为 `0.40490307723211194 m`。优化后的值由实际运行生成；代码交付阶段不预设或承诺它们会下降。

## 7. 与 Autoware 的关系

地图已经使用固定原点的 ENU 后，投影关系不再需要额外描述一个任意地图 yaw 或局部地图平移；原点与实际大地基准仍必须一致。本版本明确输出 CGCS2000 坐标描述，`map_coordinate_info.yaml` 是项目自己的坐标元数据，**不是直接交给 Autoware 的 `map_projector_info.yaml`**。

本项目已有 `gnss_datum.py` 明确实现同基准的地理坐标转换，没有实现 CGCS2000 与 WGS84 的物理基准转换。本次也没有得到经确认的基准转换参数。若部署侧要求 WGS84 LocalCartesian，需要先明确接收机输出基准、Autoware 投影器所用椭球/基准及必要转换，生成与实际 PCD 一致的投影配置。不能只将 CGCS2000 的标签改成 WGS84 就声明已经严格完成转换。

## 8. 修改范围与验证

新增模块：`gnss_joint_constraints.py`、`gnss_joint_evidence.py`、`gnss_joint_weight_policy.py`、`refine_gnss_joint.py`、`build_gnss_joint_map.py`，以及 `scripts/build_gnss_joint_map.sh`。现有数值模块仅扩展 `pose_graph_optimizer.py` 的可选 GNSS 接口；原 georeference 拟合脚本、点对测量、几何选图、原始帧可见性和融合数值实现保持原内容。

可运行新增测试：

```bash
cd "$JOINT_PROJECT"
/usr/bin/python3 -B -m unittest discover \
  -s tools/stop_go/tests -p 'test_gnss_joint*.py' -v
```

测试覆盖真实数值求解中的杆臂/姿态/G、原参考站固定、合成漂移修正、协方差与鲁棒权重、GNSS 未启用时的原行为、检查站隔离、固定原点和名单、ENU CSV 导出与单位变换残差一致、测量及摘要篡改、几何失败阻止正式导出、构建阶段融合绑定及断点恢复。具体执行环境、数量与限制见 `GNSS_JOINT_VALIDATION.json`。

首轮交付的全量回归运行共 727 项，其中 722 项通过、2 项跳过、3 项失败。失败的 3 项已在本次上传的**未修改原始代码**中独立复现，修改前后结果一致：一项旧支持集测试仍期待两次优化调用，而当前原算法会为新增支持再优化一次；另两项 FFT 缓存统计测试在当前 SciPy 1.17.0 下按原代码走 reference fallback，缓存命中/淘汰计数为零。项目记录的服务器参考环境使用 SciPy 1.8.0。这里没有为了通过测试改动旧算法、旧缓存版本许可或旧断言。之后补充的原始可见性帧恢复绑定、原始数值回执精度和受控权重回退测试另行执行；本次更新的最终数量和结果在验证 JSON 中记录。

上传中提供了完整代码、890 站位姿表、构建报告和最新 georeference；未提供 `anchors.json`、每站点云、原始帧证据及大型候选审计文件。因此本次验证包括单元测试、合成端到端计算和上传资料一致性检查，未在这里运行实际园区联合优化、GPU 射线验证或重新融合，也未生成新的园区 PCD。

项目 `source_snapshot.json` 更新为本次交付版本的校验清单，并在扩展说明中记录旧清单的摘要。历史缓存兼容性 JSON 保留原字节；它们不会因这次源码更新自动变成新运行的恢复许可。新的 GNSS 工作流使用自身的状态和源码绑定。
