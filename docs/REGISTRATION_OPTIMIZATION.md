# 配准优化与恢复（2026-11-20）

本目录是独立优化副本，原 HD_Map_Generation_Stop_Go_Clean 及正在运行的任务保持原样。默认启用已验证的目标 FFT 缓存和原生逐对检查点；CPU/GPU 流水线是可选功能，默认关闭。没有启动新一轮全量建图。

## 已实现

1. 高度—偏航搜索复用目标频谱；同一 mode 内 LRU 保留频谱上限32MiB，临时卷积数组不计入该上限。保持 float32/float64、FFT填充尺寸、通道加和顺序和候选排序。本机已验证 SciPy 1.8.0；其他版本自动使用原 fftconvolve。函数参数 fft_backend='reference' 可做旧实现对照。
2. joint 主流程每完成一个站对，先写候选检查点并 fsync，再打印完成进度。新建记录位于 registration/candidate_checkpoint。记录带参数、站对顺序、站点/原始帧证据、源码及运行库绑定；使用哈希链和独占锁。数组dtype、元组、Path、NaN/Inf位模式按旧启动器方式无损保存。断尾仅恢复完整前缀；中间损坏、错站对、错seed或绑定变化明确拒绝。
3. 可选 CPU 粗候选生产者与单进程 GPU 精配准流水线。spawn 子进程屏蔽 CUDA、限制线程，只传递候选矩阵及输入摘要；父进程核对粗点、法向、FPFH摘要后执行原精配准/验收。队列和缓存有界，任务顺序不变，失败/取消回收子进程。
4. 可选流水线的显式 pair_seed 路径在 FGR/RANSAC 各阶段调用前独立设种子，隔离部分缓存准备对随机状态的影响。默认串行/CPU路径保留原随机行为。实采检查发现：pair10跨冷/热/新进程一致，pair5的RANSAC冷/热仍不同（输入摘要、FGR和高度—偏航候选相同），因此没有宣称复现问题已解决，流水线保持默认关闭。

初始候选策略及双向配准、可观测性、原始帧射线和最终融合验收门槛保留。2026-11-21新增自动修复：连接不足时有限追加/重试候选，自动搜索至少96个height-yaw候选，默认最多2轮、总计64对；因此最终候选数量可以增加。未通过完整验收的地图仍会被拒绝。

## 下一次全量启动

项目路径：`/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized`。沿用 BUILD_SELECTED_FOUR_RUNS.md 的后台命令，PROJECT须改为本路径。CPU/GPU后端和按包并行导入均保留。已有任务不会自动获得这些优化。

GPU 默认 COARSE_WORKERS=0：目标FFT缓存和逐对保存生效，粗候选与GPU精配准仍串行。可用 `--setenv=COARSE_WORKERS=2` 请求2个CPU粗候选进程和1个GPU配准进程。该流水线只经过CPU/mock/真实spawn接口测试，本轮未与正在运行的建图争用GPU做端到端测速；默认不自动启用。

## 从新版本检查点恢复配准

使用原始 build_report.json 中记录的配准参数和已有导入站点，不重复导入；输出必须是新目录。先查看展开命令：

```bash
PROJECT=/home/cnne/workplace/HD_Map_Generation_Stop_Go_Clean_Optimized
/usr/bin/python3 -B "$PROJECT/tools/stop_go/resume_registration_checkpoint.py"   --build-report /data/HD_Map_Generation_Stop_Go_Results/原优化版本任务/build_report.json   --output-dir /data/HD_Map_Generation_Stop_Go_Results/新的配准恢复目录   --print-command
```

确认路径后去掉 --print-command 执行。它仅恢复配准，不自动执行后续融合或改写旧 build_report。也可直接用 register_stations.py 原参数，改成新的 --output-dir 并加 --resume-candidate-checkpoint 原任务/registration/candidate_checkpoint。输入/数值参数/源码变化会拒绝复用；CPU/GPU或coarse-workers切换也不能混用同一prefix。

当前正在运行的旧版本没有原生pair检查点，无法事后补出内存里的中间结果；旧work_runs检查点格式也不会被新入口未经验证直接导入。旧格式已有完整prefix恢复控制器，留在旧项目用于其历史任务。

## 验证范围

两对实采点云各确定性抽取20,000点，reference→cached→reference三轮比较，24个完整候选的矩阵、分数、顺序完全相同。height-yaw子阶段约0.793→0.631秒、0.695→0.554秒，约节省20%；不能据此宣称整对或全图加速20%。报告位于 experiments/registration_opt_20261120/fft_real_v1.json。

完整回归424项通过（1项跳过），另有4项独立检查点审查用例通过；涵盖断写、坏数据、绑定变化、错seed、worker取消、旧API兼容和CLI约束。最终仅报告seed标签修正后另复测5项CLI通过。真实种子重复性结果见同目录验证记录，pair5差异保留为未通过项。此次未做新GPU端到端/全图测速，没有停止现有服务。

## 自动修复同步（2026-11-21）

本项目根目录tools和scripts已同步经验证的自动修复逻辑，无需依赖或跳转到Clean项目。低时间持久性录包仅在原始帧证据充分时采用稳定前缀，几何和原始帧证据同窗导出。自动补配准仍调用原CPU/GPU计算后端并逐对保存；FFT缓存、原生检查点和默认关闭的coarse_workers流水线保留。源版本470项回归完成（469通过、1跳过），实采两对配准和单包自动导入通过；单包输出与人工修复字节一致。旧源码版本的检查点不能跨版本强制复用，新版本内部仍严格校验后恢复。
