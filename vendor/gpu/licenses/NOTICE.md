# 本实验随包声明

Cupoch 来源为 https://github.com/neka-nat/cupoch ，固定提交 17a8f13e9355e7634a8155b211f8ba1dd53dfefc（v0.2.11.0）。本实验对其应用 review/minimal_eigenvalue_fix.patch（3×3 特征分解数值修复）和 review/cuda_12_8_build_compatibility.patch（编译兼容）；上游许可证见 Cupoch.LICENSE。

CCCL 来源为 https://github.com/NVIDIA/cccl ，使用 v2.2.0 官方源码归档；归档 SHA-256 为 e27678a9d583f9994e591367e864425e722050a9ee1d721b2bd736b442b768d4。CCCL 源码未修改。主许可证见 CCCL-2.2.0/LICENSE，Thrust、CUB、libcudacxx 的单独许可证及相关声明也保存在对应子目录。

Cupoch 随带第三方组件的许可证按相对路径保存在 Cupoch-third_party/；系统 Eigen3 的发行包版权说明保存在 Eigen3-debian-copyright。部分源码文件还含有各自版权头，按 BUILD_RUNTIME.md 可获取固定版本的完整上游源码。本目录是随库提供的上游文本与修改说明，不表示所有依赖共用同一许可证。系统 CUDA/NVIDIA 驱动及系统库不作为本实验包再分发。
