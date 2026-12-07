# Humble 迁移依赖与验证边界

目标环境：Ubuntu 22.04 x86_64、ROS 2 Humble、CPython 3.10。ROS 先按官方文档安装并配置 apt 软件源：
https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html

`bash scripts/portable/install_dependencies.sh --backend cpu` 或 `--backend gpu` 安装本项目需要的操作系统/ROS依赖，并建立 `.venv --system-site-packages`。脚本需要联网下载 apt/PyPI 包和 sudo 权限，不会安装或更换 NVIDIA 驱动、CUDA、ROS 发行版，也不会启动建图。

`requirements-humble.txt` 固定直接依赖版本，NumPy 1.21.5、SciPy 1.8.0、Open3D 0.20.0 与原环境记录一致。PyYAML 使用有 Python 3.10 wheel 的 6.0.2，避免旧版源码安装问题。传递依赖由 pip 解析，实际完整版本保存在 `build/python_freeze.txt`，此文件才描述目标机器的实际环境；这不是完整离线软件仓库，也不保证与历史机器的传递依赖逐字一致。

2026-12-04 已核对以下官方 PyPI 元数据存在 Python 3.10 Linux x86_64 wheel：
- https://pypi.org/project/numpy/1.21.5/
- https://pypi.org/project/scipy/1.8.0/
- https://pypi.org/project/open3d/0.20.0/

GPU 使用普通 `open3d` 包（不要安装 `open3d-cpu`），预检仍会实际核对 CUDA 模块与设备可用性。CUDA 12.8 和兼容驱动须在目标机器另行安装；Cupoch 及两个项目 CUDA 内核由随附源码重新编译，具体见 `vendor/gpu/README.md`。

源码完整性、依赖加载、GPU 内核加载、实采配准质量是不同检查。迁移预检不等于新显卡的配准质量验收；编译后记录 `numerically_validated=false`，不会伪造实采验证结果。核心建图、几何验收和GNSS门槛保留。建议先用少量站点观察新环境运行情况，再进行全量建图。

当前整理机器运行 Jazzy，未在本次任务中执行 Humble 全量建图或 GPU 全量编译。迁移包保留原始已编译库以维持历史快照完整性；新目标机器应按说明重新编译，不将旧库直接视作新机器已验证运行库。
