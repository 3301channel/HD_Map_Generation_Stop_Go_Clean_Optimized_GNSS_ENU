# Resume a build after removing an existing station

本次迁移只排除 `run05_rtk/S000_20261121_174404`，保留原站号，复用已有点云和配准测量。
全局选解、位姿优化、融合和 GNSS 关联仍需重新运行；迁移完成不代表地图已经通过验收。
请保留旧建图结果、迁移目录，以及兼容性检查所需的旧代码备份：
`/home/cnne/codex/cache_migration_20261124/pre_upgrade_project`。
准备迁移文件不会启动建图；运行下方恢复脚本才会继续完整流水线。

This entry point reuses imported station clouds, their original raw-frame sidecars,
projected GNSS anchor rows, and verified pair-candidate measurements from an earlier
build. It supports a strict removal-only subset of that build. Retained stations keep
their original station labels and physical-station IDs, including gaps in numbering.
It does not support adding stations, reimporting changed clouds, changing numerical
parameters, or arbitrarily mixing code versions.

The source build for this migration is:

```
/data/HD_Map_Generation_Stop_Go_Results/campus_selected_pipeline_gnss_20261122_020109/build_report.json
```

The removed source bag is `run05_rtk/S000_20261121_174404`, whose imported label is
`run05_rtk/S0031`. Its label is identified from the recorded source identity; labels are never reassigned from the
new directory order. Source build outputs and source bags remain unchanged. The
package refers to the existing PCD and raw-frame sidecar files, so retain both the
source result directory and the migration package while the resumed build is used.

## What is reused and what runs again

| Stage | Behavior |
| --- | --- |
| Station import | Verify the package and reuse its filtered import report and session manifests; no bag reimport |
| GNSS anchors | Verify and reuse filtered existing anchor rows and their rebound configuration; no GNSS bag extraction |
| Capture segments | Recompute from the retained imported stations and projected anchors |
| Pair candidates | Load verified existing rows after removing rows touching excluded stations and remapping only indices; the existing bounded connectivity repair may add new measurements |
| Registration | Rerun joint selection, optimization, ray and final consistency checks using the original parameters |
| Fusion | Run the complete original fusion, coverage, support and conflict checks |
| Georeference | Run the original geographic validation against the new poses and fused map |

Cached candidates are measured pair evidence, not a completed map or an accepted
pose graph. Changes in the retained station set can change capture segments and
candidate retrieval. Reuse does not claim to reproduce the exact candidate schedule
of a fresh subset build. No final validation result is inherited from the old build.
The full fresh-subset retrieval schedule is not replayed; any new pair measurements
come from the ordinary bounded connectivity repair when its existing conditions apply.

The new report records the package SHA-256, source report lineage, reuse decisions,
actual environment, and every child command. Registration, fusion and georeference
validation start as `not_run`; they become passed only after the corresponding
existing checks succeed. `release_approved`, independent validation and online
localization status retain their original conservative behavior. A rejected
registration prevents fusion; a rejected fusion prevents georeferencing.

## Review the command without launching mapping

First prepare a package with `tools/stop_go/prepare_cache_migration.py`. Its preparation
step validates recorded evidence and writes a new package. It must use the explicitly
reviewed source-compatibility policy for this migration; a source mismatch is not a
generic permission to reuse results. Preparation does not launch registration,
fusion or georeferencing.

```bash
/usr/bin/python3 -B tools/stop_go/prepare_cache_migration.py \
  --build-report /data/HD_Map_Generation_Stop_Go_Results/campus_selected_pipeline_gnss_20261122_020109/build_report.json \
  --exclude-bag /data/HD_Map_Generation_Stop_Go_Data/run05_rtk/S000_20261121_174404 \
  --output-dir /absolute/path/to/NEW_PREPARED_PACKAGE \
  --compatibility-policy config/cache_migration_compatibility.json
```

Then use the shell wrapper with the actual package manifest path and an unused
result directory:

```bash
bash scripts/resume_migrated_build.sh --print-command \
  /absolute/path/to/prepared-package/manifest.json \
  /data/HD_Map_Generation_Stop_Go_Results/NEW_MIGRATED_BUILD
```

This verifies the package, prints a fully quoted command and exits. It does not
create the result directory or run mapping. Missing package manifests are errors;
the wrapper never substitutes a newly scanned bag list.

To start the complete remaining pipeline deliberately, omit `--print-command`:

```bash
bash scripts/resume_migrated_build.sh \
  /absolute/path/to/prepared-package/manifest.json \
  /data/HD_Map_Generation_Stop_Go_Results/NEW_MIGRATED_BUILD
```

The shell entry point sources ROS 2 Humble before execution. It reproduces every
recorded builder parameter, including backend, workers, cache limits, all numerical
gates, booleans, and downstream fusion options. Only the output directory, the
verified filtered input/configuration paths, and migration controls are replaced.
The original checkpoint's Python executable and OpenMP/BLAS thread environment
are replayed; registration also verifies its numerical runtime binding. Original
launcher settings `PYTHONDONTWRITEBYTECODE=1` and `MALLOC_ARENA_MAX=2` are retained.
The wrapper does not accept ad hoc parameter overrides.

The low-level builder accepts `--cache-migration MANIFEST` together with
`--cache-migration-sha256 SHA256`. The wrapper supplies the checksum automatically.
It requires the exact filtered capture manifest and GNSS configuration identified
by the package. Outputs must be new and outside the source build, package and bags.
The first version rejects source builds using road-network or motion-prior inputs
because their removal semantics require a separate compatibility review.

## Lightweight verification

The migration entry-point tests use fake stage subprocesses and temporary files;
they do not extract bags, register point clouds, initialize CUDA, or build a map.

```bash
/usr/bin/python3 -B -m unittest discover \
  -s tools/stop_go/tests -p 'test_migrated_build.py' -v
```

They cover complete parameter replay, exact input selection, print-only behavior,
unchanged source files and original identities, import/GNSS skipping, execution of
all remaining stages, and downstream blocking after registration or fusion failure.
