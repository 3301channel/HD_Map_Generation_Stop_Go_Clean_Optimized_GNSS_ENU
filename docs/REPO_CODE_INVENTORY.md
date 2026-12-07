# 代码文件清单（不含编译产物）

> 路径相对仓库根目录，括号内为字节数。
> 排除：`build/`、`.venv/`、`__pycache__/`、`*.pyc`、`*.so`、`*.log`、`*.bak_*`、`config/selected_runs/`、结果与原始 bag。
> 例外：`vendor/gpu/` 必须逐文件保持完整（含其内部 `.log`、`.pcd`、`build/` 目录），否则 `build_gpu.py` 的 `verify_vendor()` 会失败。

## 1. 主建图代码 tools/stop_go（85 个 .py + 2 个 .cu + 2 个 .sh）

共 89 个文件，1344.5 KiB

```text
tools/stop_go/audit_environment_campaign.py  (2231 B)
tools/stop_go/audit_lidar_topic.py  (5749 B)
tools/stop_go/audit_vehicle_coverage.py  (2935 B)
tools/stop_go/auto_connectivity.py  (11989 B)
tools/stop_go/auto_connectivity_runtime.py  (8476 B)
tools/stop_go/bag_reader_compat.py  (2893 B)
tools/stop_go/benchmark_target_fft.py  (4673 B)
tools/stop_go/build_gnss_joint_map.py  (41460 B)
tools/stop_go/build_graph_recovery.py  (18319 B)
tools/stop_go/build_incremental_map.py  (36036 B)
tools/stop_go/build_vehicle_map.py  (41405 B)
tools/stop_go/calibrate_intrinsics.py  (4144 B)
tools/stop_go/calibrate_pan_axis.py  (5221 B)
tools/stop_go/calibrate_range.py  (3681 B)
tools/stop_go/candidate_cache_migration.py  (53152 B)
tools/stop_go/candidate_journal.py  (16794 B)
tools/stop_go/candidate_recovery.py  (42474 B)
tools/stop_go/capture_continuity_runtime.py  (5052 B)
tools/stop_go/capture_run_selection.py  (6645 B)
tools/stop_go/capture_segments.py  (16258 B)
tools/stop_go/carla_collect_stations.py  (20321 B)
tools/stop_go/checkpoint_collection.py  (8677 B)
tools/stop_go/coarse_pipeline.py  (10127 B)
tools/stop_go/cycle_hypotheses.py  (5318 B)
tools/stop_go/evaluate_carla_station_truth.py  (3593 B)
tools/stop_go/extract_station_clouds.py  (22132 B)
tools/stop_go/final_ray_model_validation.py  (22303 B)
tools/stop_go/final_surface_visibility.py  (17164 B)
tools/stop_go/finish_vehicle_georeference.py  (3608 B)
tools/stop_go/fuse_station_map.py  (25940 B)
tools/stop_go/fusion_support.py  (28726 B)
tools/stop_go/fusion_visibility.py  (22086 B)
tools/stop_go/generate_station_plan.py  (9024 B)
tools/stop_go/global_candidates.py  (8551 B)
tools/stop_go/global_localization.py  (15871 B)
tools/stop_go/global_localize_static_scan.py  (5589 B)
tools/stop_go/gnss_datum.py  (7333 B)
tools/stop_go/gnss_georeference.py  (28387 B)
tools/stop_go/gnss_joint_constraints.py  (30767 B)
tools/stop_go/gnss_joint_evidence.py  (17113 B)
tools/stop_go/gnss_joint_weight_policy.py  (13803 B)
tools/stop_go/gnss_map_marker.py  (14233 B)
tools/stop_go/gnss_station_anchors.py  (18215 B)
tools/stop_go/gpu_gicp.py  (5001 B)
tools/stop_go/gpu_neighbors.py  (2397 B)
tools/stop_go/gpu_runtime_binding.py  (5885 B)
tools/stop_go/gpu_validation.py  (13891 B)
tools/stop_go/graph_upgrade_candidate_cache.py  (29704 B)
tools/stop_go/import_vehicle_bags.py  (38795 B)
tools/stop_go/incremental_candidate_cache.py  (18287 B)
tools/stop_go/joint_hypotheses.py  (50988 B)
tools/stop_go/joint_registration.py  (41396 B)
tools/stop_go/local_recovery.py  (7932 B)
tools/stop_go/localization_provenance.py  (8811 B)
tools/stop_go/localize_static_scan.py  (3638 B)
tools/stop_go/mapping_backend.py  (4326 B)
tools/stop_go/motion_constraints.py  (5094 B)
tools/stop_go/pose_graph_optimizer.py  (38837 B)
tools/stop_go/prepare_cache_migration.py  (1004 B)
tools/stop_go/prepare_vehicle_trial.py  (5604 B)
tools/stop_go/print_capture_commands.py  (1098 B)
tools/stop_go/publish_pcd_map.py  (2713 B)
tools/stop_go/ray_consistency.py  (8481 B)
tools/stop_go/ray_kernel.py  (13018 B)
tools/stop_go/ray_model_validation.py  (17410 B)
tools/stop_go/refine_gnss_joint.py  (22854 B)
tools/stop_go/register_stations.py  (96743 B)
tools/stop_go/registration_threads.py  (1934 B)
tools/stop_go/release_ndt_map.py  (13147 B)
tools/stop_go/resume_migrated_build.py  (5979 B)
tools/stop_go/resume_registration_checkpoint.py  (3857 B)
tools/stop_go/retrieval_similarity.py  (3094 B)
tools/stop_go/road_network.py  (17470 B)
tools/stop_go/stable_structure_constraints.py  (56418 B)
tools/stop_go/stationary_import.py  (5473 B)
tools/stop_go/stationary_interval.py  (13441 B)
tools/stop_go/strict_gpu_normals.py  (4907 B)
tools/stop_go/strict_normal_kernel.py  (8770 B)
tools/stop_go/target_fft_cache.py  (4652 B)
tools/stop_go/validate_control_points.py  (4423 B)
tools/stop_go/validate_static_map.py  (25844 B)
tools/stop_go/validate_vehicle_map.py  (9544 B)
tools/stop_go/validation_backend.py  (1978 B)
tools/stop_go/validation_provenance.py  (12131 B)
tools/stop_go/visibility_evidence.py  (26748 B)
tools/stop_go/build_normal_kernel.sh  (587 B)
tools/stop_go/build_ray_kernel.sh  (378 B)
tools/stop_go/ray_cuda.cu  (10838 B)
tools/stop_go/strict_normal_cuda.cu  (12785 B)
```

## 2. 公共库 tools/hdmap_common

共 3 个文件，12.4 KiB

```text
tools/hdmap_common/__init__.py  (72 B)
tools/hdmap_common/pcd_io.py  (9530 B)
tools/hdmap_common/poses.py  (3130 B)
```

## 3. 回归测试 tools/stop_go/tests（含 1 个独立参考夹具）

共 65 个文件，793.0 KiB

```text
tools/stop_go/tests/fixtures/final_surface_visibility_reference.py  (16114 B)
tools/stop_go/tests/test_angular_reverse_exclusion.py  (3723 B)
tools/stop_go/tests/test_auto_connectivity.py  (9149 B)
tools/stop_go/tests/test_auto_connectivity_runtime.py  (14719 B)
tools/stop_go/tests/test_bag_reader_compat.py  (9929 B)
tools/stop_go/tests/test_bounded_solver_restart.py  (7950 B)
tools/stop_go/tests/test_candidate_cache_migration.py  (18348 B)
tools/stop_go/tests/test_candidate_journal.py  (13737 B)
tools/stop_go/tests/test_candidate_recovery.py  (30275 B)
tools/stop_go/tests/test_candidate_recovery_append.py  (20746 B)
tools/stop_go/tests/test_candidate_recovery_runtime.py  (12742 B)
tools/stop_go/tests/test_capture_continuity_runtime.py  (7092 B)
tools/stop_go/tests/test_capture_run_selection.py  (10246 B)
tools/stop_go/tests/test_capture_segments.py  (12484 B)
tools/stop_go/tests/test_checkpoint_collection.py  (8005 B)
tools/stop_go/tests/test_coarse_pipeline.py  (19846 B)
tools/stop_go/tests/test_final_ray_traversal.py  (4731 B)
tools/stop_go/tests/test_final_surface_visibility.py  (5939 B)
tools/stop_go/tests/test_fusion_surface_kernel.py  (14269 B)
tools/stop_go/tests/test_fusion_surface_visibility.py  (10252 B)
tools/stop_go/tests/test_gnss_datum.py  (4710 B)
tools/stop_go/tests/test_gnss_georeference.py  (13900 B)
tools/stop_go/tests/test_gnss_joint_build.py  (32523 B)
tools/stop_go/tests/test_gnss_joint_constraints.py  (14846 B)
tools/stop_go/tests/test_gnss_joint_optimizer.py  (20037 B)
tools/stop_go/tests/test_gnss_joint_refinement.py  (29647 B)
tools/stop_go/tests/test_gnss_joint_visibility_binding.py  (5127 B)
tools/stop_go/tests/test_gnss_joint_weight_policy.py  (19367 B)
tools/stop_go/tests/test_gnss_joint_weight_tradeoff.py  (8100 B)
tools/stop_go/tests/test_gnss_map_marker.py  (10106 B)
tools/stop_go/tests/test_gnss_pipeline.py  (3993 B)
tools/stop_go/tests/test_gnss_station_anchors.py  (11083 B)
tools/stop_go/tests/test_gnss_validation_compat.py  (8392 B)
tools/stop_go/tests/test_graph_recovery_build.py  (13733 B)
tools/stop_go/tests/test_graph_upgrade_candidate_cache.py  (18834 B)
tools/stop_go/tests/test_import_workers_cli.py  (4581 B)
tools/stop_go/tests/test_incremental_build.py  (15721 B)
tools/stop_go/tests/test_incremental_candidate_cache.py  (16638 B)
tools/stop_go/tests/test_initial_pose_rotation_repair.py  (7477 B)
tools/stop_go/tests/test_joint_global_initialization.py  (9530 B)
tools/stop_go/tests/test_joint_hypotheses.py  (11378 B)
tools/stop_go/tests/test_joint_refinement.py  (11853 B)
tools/stop_go/tests/test_joint_session_components.py  (10281 B)
tools/stop_go/tests/test_lazy_cloud_preparation.py  (4122 B)
tools/stop_go/tests/test_local_support_bound.py  (6497 B)
tools/stop_go/tests/test_mapping_backend_cli.py  (10048 B)
tools/stop_go/tests/test_migrated_build.py  (13217 B)
tools/stop_go/tests/test_migrated_registration_adapter.py  (3651 B)
tools/stop_go/tests/test_mixed_structure_validation.py  (23287 B)
tools/stop_go/tests/test_motion_hypotheses.py  (15429 B)
tools/stop_go/tests/test_parallel_import.py  (12283 B)
tools/stop_go/tests/test_parallel_ray_prefetch.py  (3337 B)
tools/stop_go/tests/test_partial_surface_optimizer.py  (17417 B)
tools/stop_go/tests/test_pipeline_cli.py  (5882 B)
tools/stop_go/tests/test_ray_model_bounds.py  (18105 B)
tools/stop_go/tests/test_resume_registration_checkpoint.py  (6599 B)
tools/stop_go/tests/test_retrieval_similarity.py  (13489 B)
tools/stop_go/tests/test_segment_pairing.py  (9307 B)
tools/stop_go/tests/test_stable_structure_constraints.py  (34130 B)
tools/stop_go/tests/test_stationary_import.py  (4093 B)
tools/stop_go/tests/test_stationary_interval.py  (6306 B)
tools/stop_go/tests/test_structure_refinement_integration.py  (17974 B)
tools/stop_go/tests/test_surface_footprint_vectorized.py  (3954 B)
tools/stop_go/tests/test_target_fft_cache.py  (5721 B)
tools/stop_go/tests/test_vehicle_registration.py  (25014 B)
```

## 4. 应用 apps（gnss_live 实时显示 + auto_station_recovery 监督器）

共 21 个文件，206.7 KiB

```text
apps/auto_station_recovery/cache_chain.py  (21768 B)
apps/auto_station_recovery/policy.py  (29792 B)
apps/auto_station_recovery/quarantine.py  (10172 B)
apps/auto_station_recovery/supervisor.py  (15376 B)
apps/auto_station_recovery/tests/test_cache_chain.py  (12364 B)
apps/auto_station_recovery/tests/test_policy.py  (14911 B)
apps/auto_station_recovery/tests/test_quarantine.py  (6632 B)
apps/auto_station_recovery/tests/test_supervisor.py  (9578 B)
apps/gnss_live/APP_FILES.sha256  (999 B)
apps/gnss_live/README.md  (7376 B)
apps/gnss_live/VALIDATION.json  (1997 B)
apps/gnss_live/gnss_live.rviz  (2544 B)
apps/gnss_live/node.py  (12542 B)
apps/gnss_live/presentation.py  (15382 B)
apps/gnss_live/resolve_display.py  (4664 B)
apps/gnss_live/start.sh  (5470 B)
apps/gnss_live/tests/launcher_fixture.py  (2490 B)
apps/gnss_live/tests/smoke_ros.py  (7379 B)
apps/gnss_live/tests/test_launcher.py  (11599 B)
apps/gnss_live/tests/test_node.py  (2343 B)
apps/gnss_live/tests/test_presentation.py  (16234 B)
```

## 5. 启动脚本 scripts

共 17 个文件，88.9 KiB

```text
scripts/auto_recover_build.sh  (575 B)
scripts/build_all_runs.sh  (7093 B)
scripts/build_campus_698.sh  (4136 B)
scripts/build_gnss_five_runs.sh  (6786 B)
scripts/build_gnss_joint_map.sh  (649 B)
scripts/build_graph_recovery.sh  (579 B)
scripts/build_incremental_map.sh  (583 B)
scripts/build_selected_four_runs.sh  (6621 B)
scripts/portable/build_gpu.py  (27539 B)
scripts/portable/check_environment.py  (3693 B)
scripts/portable/install_dependencies.sh  (2242 B)
scripts/portable/install_runtime.py  (7539 B)
scripts/portable/run_fresh.py  (13743 B)
scripts/portable/run_fresh.sh  (1459 B)
scripts/portable/tests/test_runtime_install.py  (4841 B)
scripts/portable/verify_bundle.py  (1616 B)
scripts/resume_migrated_build.sh  (1381 B)
```

## 6. 配置 config（不含运行期生成的 selected_runs）

共 20 个文件，417.4 KiB

```text
config/build_runs.json  (94 B)
config/cache_migration_compatibility.json  (19096 B)
config/campus_698_20261120.json  (163846 B)
config/gnss_cgcs2000.json  (1613 B)
config/gnss_measured.json  (1557 B)
config/gnss_run05.json  (945 B)
config/graph_upgrade_compatibility.json  (21609 B)
config/graph_upgrade_compatibility_20261125_consensus.json  (22486 B)
config/graph_upgrade_compatibility_20261125_solver.json  (21822 B)
config/graph_upgrade_compatibility_20261126_precision.json  (22530 B)
config/graph_upgrade_compatibility_20261126_uniform.json  (22542 B)
config/incremental_cache_compatibility.json  (20106 B)
config/incremental_cache_compatibility_20261125.json  (20931 B)
config/incremental_cache_compatibility_20261125_consensus.json  (21432 B)
config/incremental_cache_compatibility_20261125_solver.json  (21126 B)
config/incremental_cache_compatibility_20261126_precision.json  (21816 B)
config/incremental_cache_compatibility_20261126_uniform.json  (22212 B)
config/incremental_run06_datum_confirmation.json  (1003 B)
config/migration_runs.json  (153 B)
config/selected_runs_preparation_20261120.json  (465 B)
```

## 7. 文档 docs/（含原根目录说明文档）

共 20 个文件，228.1 KiB

```text
docs/AUTO_STATION_RECOVERY.md  (4313 B)
docs/BUILD_ALL_RUNS_GNSS.md  (6643 B)
docs/BUILD_COMMANDS.md  (3228 B)
docs/BUILD_SELECTED_FOUR_RUNS.md  (7865 B)
docs/CACHE_MIGRATION.md  (6713 B)
docs/CAPTURE_SEGMENTS.md  (3529 B)
docs/CURRENT_RUN_COMMANDS.md  (24630 B)
docs/DATA_EXCLUSIONS.md  (990 B)
docs/DEPENDENCIES_HUMBLE.md  (2086 B)
docs/GNSS_JOINT_ENU.md  (22633 B)
docs/GPU_BACKENDS.md  (5823 B)
docs/GRAPH_RECOVERY.md  (10168 B)
docs/INCREMENTAL_BUILD.md  (6958 B)
docs/MIGRATION_HUMBLE.md  (12459 B)
docs/PERFORMANCE_UPDATE.md  (3432 B)
docs/REGISTRATION_OPTIMIZATION.md  (5400 B)
docs/WORK_RUNS_MIGRATION_AUDIT.md  (3090 B)
docs/仓库上传_运行步骤与数据格式.md  (16604 B)
docs/建图流程与函数调用详解.md  (85573 B)
docs/测试迁移说明.md  (1486 B)
```

## 8. 验证与实验（仅 .py/.json）

共 7 个文件，441.1 KiB

```text
experiments/registration_opt_20261120/coarse_seed_real_v1.json  (174354 B)
experiments/registration_opt_20261120/coarse_seed_real_v1_fresh_process.json  (58333 B)
experiments/registration_opt_20261120/fft_real_v1.json  (16656 B)
experiments/registration_opt_20261120/parent_source_snapshot.json  (14142 B)
experiments/registration_opt_20261120/review_tests/test_checkpoint_review.py  (3393 B)
experiments/registration_opt_20261120/validate_coarse_seed.py  (7285 B)
experiments/registration_opt_20261120/work_runs_migration_audit.json  (177502 B)
```

## 9. 仓库根目录文件

共 12 个文件，3100.8 KiB

```text
.gitignore  (203 B)
GNSS_JOINT_BASELINE_SOURCE_SNAPSHOT.json  (65771 B)
GNSS_JOINT_CHANGELOG.json  (4913 B)
GNSS_JOINT_VALIDATION.json  (7849 B)
MIGRATION.json  (22241 B)
MIGRATION_COMPLETION.json  (900 B)
PORTABLE_MANIFEST.json  (2961952 B)
PROJECT_FILES.sha256  (31076 B)
README.md  (8652 B)
environment_reference.json  (320 B)
requirements-humble.txt  (328 B)
source_snapshot.json  (71059 B)
```

## 10. 第三方 GPU 源码 vendor/gpu（体积主体，建议 submodule/LFS）

| 子目录 | 内容 | 体积 |
| --- | --- | --- |
| `vendor/gpu/cccl-2.2.0/` | NVIDIA CCCL 2.2.0 源码（CUB / Thrust / libcudacxx） | ~113 MB |
| `vendor/gpu/cupoch_source/` | Cupoch 源码、Eigen 等第三方，含 examples/testdata | ~122 MB |
| `vendor/gpu/cccl_v2.2.0.tar.gz` | 上游源码包，`build_gpu.py` 校验其哈希，**必须保留** | 6.5 MB |
| `vendor/gpu/SOURCE_MANIFEST.json` | 逐文件大小与哈希（编译前强校验） | 3.5 MB |
| `vendor/gpu/patches/` | `minimal_eigenvalue_fix.patch`、`cuda_12_8_build_compatibility.patch` | ~12 KB |
| `vendor/gpu/licenses/` | 第三方许可证 | ~516 KB |

不含 vendor 的文件统计：**254 个文件，6.48 MiB**；vendor 约 245 MB。

## 11. 必须排除的编译产物与二进制

| 路径 | 说明 |
| --- | --- |
| `build/portable/` | CMake 编译中间产物、目标文件与日志 |
| `.venv/` | 本机 Python 虚拟环境 |
| `tools/stop_go/libray_cuda.so`、`libstrict_normal_cuda.so` | CUDA 核，本机编译生成（约 61 MB） |
| `runtime/cupoch_patched/cupoch/*.so` | 修补后的 Cupoch 扩展 |
| `config/selected_runs/*.json` | 每次运行自动生成的输入清单 |

> `build_gpu.py` 在编译前会强校验 `vendor/gpu/` 的文件集合与 `SOURCE_MANIFEST.json` 完全一致，
> 因此**不能裁剪 vendor 内的 examples/testdata/docs 等文件**，否则 GPU 编译入口直接报错。
