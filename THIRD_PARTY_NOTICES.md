# 来源与许可

本包是课题组实验复现材料，新增的编辑器、实验脚本和移机工具与上游组件分别放置；不改变上游代码、模型或数据的权利归属。

- SONIC 上游：NVlabs/GR00T-WholeBodyControl，固定提交 `b042411fae38ee4d1af9aac82a37a1f8d14d6dd0`。原许可证完整保留在 `takeover/vendor/sonic/LICENSE`，其中分别列出代码 Apache-2.0 与模型 NVIDIA Open Model License。本包含本地部署修补版本：TensorRT Enterprise 版本宏解析兼容，以及优先使用明确指定的 CUDA 路径，避免误选系统中另一版本。
- Unitree SDK2、CycloneDDS 等原有许可证保留在 vendor 对应目录。
- `.runtime/native-deps/` 是 Ubuntu 24.04 原生依赖子集，版权文件保留在 `usr/share/doc/`。来源及校验记录在 `tools/native_packages.json`。
- ONNX Runtime C++ 1.16.3：Microsoft/onnxruntime；原 MIT LICENSE 与 ThirdPartyNotices 随附在 `.runtime/onnxruntime-1.16.3/`。
- MediaPipe Pose Landmarker 模型来源、下载链接与 SHA256：`human_motion/sources.json`；项目来源 Google MediaPipe。
- 真人样例来自 BEHAVE：<https://virtualhumans.mpi-inf.mpg.de/behave/>，许可说明：<https://virtualhumans.mpi-inf.mpg.de/behave/license.html>。本包只附三组派生动作输入、已遮脸预览及来源说明，不附原始 RGB 视频。用于课题组非商业研究复现，后续使用遵循源数据条件。
- NVIDIA TensorRT / CUDA SDK 不随包分发；`tools/fetch_sdk.py` 按固定的官方 URL 和 SHA256 下载。使用这些组件仍适用 NVIDIA 的条款。

本包包含一组已脱敏的本地实验输入、结果、视频、G1 模型和 SONIC ONNX 权重，来源及适用许可见上文和 repro/local_trial_20261123.md；不包含原电脑的 Python 虚拟环境、TensorRT GPU 缓存、完整物理 sim.jsonl 日志、账号或凭据。

third_party/sonic/LICENSE 保留 SONIC 上游完整许可证；third_party/sonic/policy/release/ 的权重遵循其中 NVIDIA Open Model License，third_party/sonic/g1/ 模型资产保留原来源声明。SONIC 源码仍按 repro/README.md 固定上游提交获取。
