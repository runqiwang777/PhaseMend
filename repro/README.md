# PhaseMend reproduction guide

## Scope and current status

This repository contains first-party controller/adapter code, offline replay entry points, Python lock files, and tools for acquiring the pinned SONIC source and NVIDIA SDK. The latest checked-in experiment is exploratory: SONIC initializes the G1 simulation and a separate contact-phase inverse-dynamics QP follows prerecorded motion. It is not live camera-to-robot tracking or proof of full human/robot alignment.

A clean end-to-end replay has **not** yet passed. The repository does not currently include the derived motion input (`joint_reference_candidate.npz`) or a complete, reviewed source-motion-to-reference preparation command. Do not treat the stage report as clean-machine reproduction evidence.

## External requirements and licenses

- Ubuntu 24.04 x86_64 with a supported NVIDIA driver/GPU.
- CUDA 12.9 SDK components and TensorRT 10.13.0.35. The checked-in helper downloads packages from NVIDIA and verifies SHA256; it does not install the driver.
- Python 3.10, CMake, C++ compiler, Git LFS, MuJoCo system libraries, and FFmpeg.
- SONIC source is pinned to upstream commit `b042411fae38ee4d1af9aac82a37a1f8d14d6dd0` in [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl). Model weights and upstream code remain under their upstream licenses. See `THIRD_PARTY_NOTICES.md`.
- Obtain CMU motion source separately under its license and derive the reference file required by the replay. No raw motion archives or third-party SDK binaries are stored here.

## Setup

From the repository root in Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake curl git git-lfs python3.10 python3.10-venv ffmpeg libgl1 libegl1 libglfw3 libglib2.0-0 libz-dev
git lfs install

git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git takeover/vendor/sonic
git -C takeover/vendor/sonic checkout b042411fae38ee4d1af9aac82a37a1f8d14d6dd0
git -C takeover/vendor/sonic submodule update --init --recursive
git -C takeover/vendor/sonic lfs pull

python3.10 tools/verify_package.py
python3.10 tools/setup_python.py sim --python "$(command -v python3.10)"
python3.10 tools/fetch_sdk.py --plan
python3.10 tools/fetch_sdk.py --sdk-dir "$HOME/.cache/phasemend-sdk"
```

Keep the SDK extraction directory on a Linux filesystem, for example `$HOME/.cache/phasemend-sdk`; Windows-mounted WSL drives may not support the symlinks in the SDK packages. The Python environment defaults to `$HOME/.cache/phasemend/venvs/sim`. Pass that path to the setup tool explicitly if you need to keep virtual environments outside the checkout.

Acquire and prepare the derived reference before building/running. The exact preparation command is not yet in this repository; this is an outstanding reproducibility gap.

```bash
SIM_PY="$HOME/.cache/phasemend/venvs/sim/bin/python"
python3.10 tools/configure.py \
  --python "$SIM_PY" \
  --cuda-root "$HOME/.cache/phasemend-sdk/staging/usr/local/cuda-12.9" \
  --tensorrt-root "$HOME/.cache/phasemend-sdk/TensorRT-10.13.0.35"
python3.10 tools/build_controller.py --jobs 2
PHASEMEND_PYTHON="$SIM_PY" ./takeover/run.sh doctor
```

## Offline replay entry point

Once `data/reference/joint_reference_candidate.npz` and its companion `preflight.json` are prepared, run from the repository root:

```bash
export PHASEMEND_WORKSPACE="$PWD/workspace"
export PHASEMEND_REFERENCE_DIR="$PWD/data/reference"
export PHASEMEND_CONTACT_QP_GAIT=1
export PHASEMEND_PYTHON="$HOME/.cache/phasemend/venvs/sim/bin/python"
export PYTHONPATH="takeover:human_motion/scripts${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
"$PHASEMEND_PYTHON" experiments/run_wholebody_sonic_trial.py \
  0.10 9 0.70 0.15 0.02 human_reference 1.0 reproduction 1.0
```

This is simulation-only. It does not enable real-robot transport. Preserve the command, generated run folder, logs, metrics, and reference SHA256 for an actual reproduction report.

## Acceptance criteria

1. A clean Ubuntu 24.04 setup completes; record OS, driver, CUDA, TensorRT, and Python versions.
2. SONIC LFS assets and SDK checksums verify; the controller builds and `doctor` passes.
3. The motion-source provenance, preparation command, derived-reference checksum, and license are documented.
4. The replay completes the expected duration without timeout, frozen target, initialization failure, or safety abort; output metrics are compared with the stage report.
5. Repeat successfully from a second clean checkout.

Until all criteria pass, status is **setup scripts partially validated; end-to-end replay unverified**.

## Privacy

Do not commit `takeover/runtime.json`, user environment reports, raw motion datasets, model binaries, or run outputs. `.gitignore` excludes machine-local configuration and generated data. The current `main` text tree has been searched for local account names, home-directory paths, and contact handles. Historical commits and references may still expose previous objects, and media Office metadata has not yet been comprehensively audited; history/cache cleanup remains open.

