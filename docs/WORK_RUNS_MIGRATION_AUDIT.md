# work_runs 迁移核查（2026-11-20）

结论：确有运行、恢复和诊断辅助入口漏接；核心配准、射线、融合算法并未整体遗漏。旧干净项目的构建脚本显式排除历史work_runs并直接调用register_stations.py，因此旧外层启动器提供的逐对落盘未被调用。这是迁移遗漏，与CPU/GPU限制无关。

本次审计以实际完成的698站 build_report/fusion_build_report 命令为入口，再对照源码调用；没有把仅仅同名的文件当成已迁移。遍历1646个代码文件，其中1178份冻结工具快照、341份测试、127份外部辅助代码；不是1646个独立功能。

|功能|旧work_runs实现|原Clean状态|本次优化副本|
|---|---|---|---|
|逐站对持久化|registration_checkpoint_launcher 包装 collect_pair_metrics，原子写入pair_checkpoints|主入口漏接，候选全完成才写joint_candidates.json|新增原生精确类型journal，fsync/锁/绑定/完整前缀恢复；不是直接复用旧格式|
|完整候选图恢复|controller生成计划，校验停止状态、组件、来源|candidate_recovery图恢复算法已在tools；外层通用控制器缺失|增加新journal配准恢复入口；旧控制器整个能力集尚未迁移|
|仅重跑融合/失败归档|fusion_surface_run/controller等|fuse_station_map入口存在，任务编排未迁|仍可直接调用融合入口，本次没有搬入数据固定控制器|
|运行监控|process.json记录PID/boot/source，quiet_stage_monitor记录结束事件|systemd启动命令、日志和失败状态存在；同等监控入口未迁|本次未补通用监控，不启动新服务|
|逐站导入receipt与静止QC|parallel_import写station_checkpoints，stationary_qc/full_temporal_qc比较原始首末帧|按包并行已迁；receipt格式和运动/天气诊断入口未迁|本次未补；旧导入脚本明确No resume，不能误称支持导入自动续跑|
|射线/融合加速|历史最终工具快照里的并行、缓存和几何实现|已迁入tools，并增加GPU backend|保持原实现和验收门槛|
|环境/来源绑定|控制器校验服务停止、冻结版本及输入|source_snapshot、GPU预检、manifest绑定、ROS兼容已迁；全过程控制器校验未全迁|新的journal额外绑定源码/输入/运行库|

核对最终数值模块的60个函数/类定义：59个AST完全相同；另一处final_direction_check增加GPU provider路径。这个结果只覆盖已列出的最终数值模块，不表示全部历史代码都已审计为等价。

旧历史脚本常固定698站、旧目录和特定恢复计划，直接复制后作为默认入口可能读错版本/数据。应把可复用运行能力接入通用主流程并加测试；仿真、参数搜索、一次性分析、冻结快照与历史结果不必混入正式运行入口。

完整证据（实际命令、源文件位置、SHA和限制）见 experiments/registration_opt_20261120/work_runs_migration_audit.json。此审计会明确保留尚未迁移的项目，不把本次新增journal描述成完整恢复链已经全部修好。
