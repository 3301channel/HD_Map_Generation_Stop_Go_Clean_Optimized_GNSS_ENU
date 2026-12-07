# GPU 源码包与本机重建

此目录包含 Cupoch 固定提交 `17a8f13e9355e7634a8155b211f8ba1dd53dfefc` 的已修复源码、构建所需的七个已展开子模块、CCCL 2.2.0 完整源码与原始归档、两个原始补丁和许可证。新机器不需要访问历史工作目录，也不需要在构建时下载 Cupoch 依赖。系统开发包和 CUDA Toolkit 须先安装。

`SOURCE_MANIFEST.json` 对本目录除清单自身以外的全部文件记录字节长度和 SHA-256；路径相对本目录。`SOURCE_PROVENANCE.json` 记录上游版本、子模块提交、补丁、去除项和符号链接处理。源码**已经应用补丁**，构建器不会重复打补丁。原有数值源码与 CUDA 兼容补丁保持原样。

已去除 Git 元数据、历史生成头文件和随上游附带的 Windows 预编译库/工具。有效的内部相对符号链接已展开为普通文件或目录；两个无效的 CCCL 测试链接被省略，均不参与构建。源码中的示例数据、声明和许可证保留。`thrust/internal/build` 及 `tinyobjloader/build.ninja` 是上游构建定义，属于源码。

## 目标环境

- Ubuntu 22.04 x86_64、ROS 2 Humble、CPython 3.10 及 `python3.10-dev`。
- CUDA Toolkit **12.8**、兼容的 NVIDIA 驱动、GCC/G++ **11**。
- CMake **3.22 至 3.x**、Ninja、pkg-config、binutils、Eigen **3.4.0**、OpenGL/X11 开发库。
- Cupoch 构建使用系统 Eigen；未展开的 Eigen、GoogleTest、RMM 子模块及 libSGM 嵌套 GoogleTest 均不参与此配方：`BUILD_EIGEN3=OFF`、`BUILD_UNIT_TESTS=OFF`、`USE_RMM=OFF`。运行时还需 CUDA 版 Open3D 和主项目记录的 Python/ROS 依赖。

此配方继承已记录的 Ubuntu 22.04 / CMake 3.22.1 / Python 3.10 / CUDA 12.8 构建方式。架构支持选择 `75, 80, 86, 87, 89, 90`；不固定为原机器的 `sm_89`。`auto` 查询可见 GPU 的 compute capability，若设备架构不同会要求显式选择。其他架构需要另行确认兼容的 CCCL、Open3D 与构建配方，不能仅凭 NVCC 识别其编号断言可用。

## 在新机器构建

从项目根目录执行，先按主项目迁移说明准备依赖：

```bash
.venv/bin/python scripts/portable/verify_bundle.py
.venv/bin/python scripts/portable/build_gpu.py \
  --python .venv/bin/python --cuda-root /usr/local/cuda-12.8 \
  --cuda-arch auto --jobs 2
```

`--cuda-root` 默认按 `CUDA_ROOT`、`CUDA_HOME`、常规安装位置和 NVCC 路径查找 Toolkit 12.8。`--cuda-arch` 也接受 `8.9` 或 `sm_89` 形式。在没有 GPU 访问的构建机上，必须同时给出 `--compile-without-gpu-access` 和明确的架构；该选项只允许编译，不能省略目标机器运行前的环境检查。

构建器先验证项目和 vendor 清单，记录初始 `source_snapshot.json` 摘要，再把 Cupoch 源码复制到 `build/portable/gpu/source/cupoch`，将两个 CUDA 内核复制到旁边的 `kernels`。CMake 生成的三个源码头文件仅写入这份副本。CCCL 头文件仅被读取，`vendor/gpu` 不会被改写。构建目录、日志和产物全部在 `build/portable/gpu` 内。

配方同时设置 `CMAKE_CUDA_ARCHITECTURES` 和旧 FindCUDA 使用的 `CUDA_ARCH_BIN`，先构建 `ext_turbojpeg` 再构建 Cupoch，并核对 GICP 的 CCCL 头文件优先级、原有 fast math 和目标架构。两个自定义内核继续禁用 FMA；法向内核还保留精度相关参数。没有修改数值算法。

已有构建目录不会自动覆盖。只有源码清单、内核摘要、Python、CUDA、编译器、GPU 检测与构建请求完全相同，才能用 `--resume` 继续。要更换源码、工具链或目标架构，先明确把旧 `build/portable/gpu` 和 `build/portable/gpu_build.json` 移到项目外保存，再重新构建。

## 安装新产物

构建成功后会产生 `build/portable/gpu_build.json`。收据只列出三个目标库的绝对构建路径和 SHA-256，并包含源码、工具链、内核参数、ELF 导出与 `ldd` 链接检查结果。随后执行：

```bash
.venv/bin/python scripts/portable/install_runtime.py \
  --receipt build/portable/gpu_build.json
.venv/bin/python scripts/portable/check_environment.py --backend gpu
```

安装器负责把这三个库装入项目并更新完整性绑定。构建器本身不安装、不绕过绑定、不导入 Cupoch、不执行 GPU 数值测试或建图。`status: built` 只表示编译和链接检查通过；`numerically_validated: false` 明确保留。目标服务器完成环境检查后，可自行选择少量数据进行检查，再决定是否执行正式建图。此迁移准备没有在当前 Jazzy/Python 3.12 主机上进行 Humble GPU 编译或运行验证。

## 文件与许可

- `cupoch_source/`：已修复的 Cupoch 和所有启用的第三方源文件，原许可证保留在原位置。
- `cccl-2.2.0/`、`cccl_v2.2.0.tar.gz`：固定 CCCL 头文件树与归档；编译使用展开目录。
- `patches/minimal_eigenvalue_fix.patch`：原数值修复。
- `patches/cuda_12_8_build_compatibility.patch`：原 CUDA 12.8 头文件/CCCL 兼容修复。
- `licenses/`：从原构建材料保留的集中许可证与归属说明；其中历史构建/测试描述只用于追溯，不是新机器验证结论。
