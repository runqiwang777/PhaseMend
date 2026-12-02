# PhaseMend reproduction guide

## Scope and status

This repository contains first-party controller/adapter code, offline replay entry points, setup scripts, and a converter for the CMU ASF/AMC source motion. The latest experiment is exploratory: SONIC initializes the G1 simulation and a separate contact-phase inverse-dynamics QP follows prerecorded motion. This is not live camera-to-robot tracking or proof of complete human/robot alignment.

A clean end-to-end replay has **not** passed. The repository includes the CMU converter and a parameterized whole-body kinematic preflight with a generic G1 standing anchor. The converter was previously checked against the reviewed CMU 13_30 candidate (2,465 frames at 120 Hz; maximum numeric difference below `5e-15`). The preflight and clean SONIC replay have not yet passed in a clean Linux environment; generated motion/reference files are intentionally omitted and must be recreated locally.

## External requirements and licenses

- Ubuntu 24.04 x86_64 with a supported NVIDIA driver/GPU.
- CUDA 12.9 SDK components and TensorRT 10.13.0.35. The helper downloads packages from NVIDIA and verifies SHA256; it does not install the driver.
- Python 3.10, CMake, C++ compiler, Git LFS, MuJoCo system libraries, and FFmpeg.
- SONIC is pinned to upstream commit `b042411fae38ee4d1af9aac82a37a1f8d14d6dd0` in [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl). See `THIRD_PARTY_NOTICES.md` for upstream licensing.
- Obtain CMU subject 13 skeleton and trial 30 files (`13.asf`, `13_30.amc`) from the [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu/). CMU permits copying, modification, and redistribution, but not resale, including converted forms. Do not commit raw motion files. Include this acknowledgment in publications: “The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.” See the database [usage terms](https://mocap.cs.cmu.edu/) and [FAQ](https://mocap.cs.cmu.edu/faqs.php).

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

Keep the SDK extraction directory on a Linux filesystem, for example `$HOME/.cache/phasemend-sdk`. Windows-mounted WSL drives may not support the SDK package symlinks. The Python environment defaults to `$HOME/.cache/phasemend/venvs/sim`.

## Convert CMU motion

Acquire the licensed CMU files as described above. The converter generates a source-only human skeleton candidate; it does not create robot joint targets.

```bash
CMU_DIR="/path/to/CMU/subject-13"
python3.10 tools/prepare_cmu_motion.py \
  --asf "$CMU_DIR/13.asf" \
  --amc "$CMU_DIR/13_30.amc" \
  --output human_motion/data/cmu13_30
sha256sum human_motion/data/cmu13_30/human_skeleton_candidate.npz \
  human_motion/data/cmu13_30/geometry_audit.json
```

This converter was run on CMU 13_30: it generated 2,465 frames at 120 Hz. Positions, rotations, joint names, edges, and knee channels match the reviewed source candidate to floating-point precision (maximum numeric difference below `5e-15`). This validates source conversion only. The downstream motion-to-robot retargeting command and its acceptance checks are not yet published as a verified clean-room workflow.

## Human-to-G1 kinematic preflight

After converting CMU motion, generate the robot reference locally. The preflight checks joint limits, planted feet, torso orientation, lower-body segment directions, arm targets, and self-collision; it does not command the robot or prove dynamic stability.

```bash
python3.10 experiments/preflight_human_motion.py \
  --motion human_motion/data/cmu13_30/human_skeleton_candidate.npz \
  --anchor-config configs/g1_reference_anchor.json \
  --output data/reference \
  --lower-scale 0.10 --arm-grid 0.12 \
  --arm-scale-left 0.12 --arm-scale-right 0.10 \
  --feet-scale 0.10 --torso-scale 0.10 --root-scale 0.10 \
  --root-slack-limit-m 0.05 --foot-position-tolerance-m 0.003 \
  --foot-orientation-tolerance-deg 3 \
  --start-time 9.25 --end-time 13.25 \
  --playback-slowdown 9.0 --max-nfev 500
```

The `.gitignore` excludes the generated reference and raw motion. Save the command output and SHA256 locally for a reproducibility report. Until this command passes on a clean Linux setup, the generated robot reference is not a verified artifact.

## Build and environment check

After a reviewed robot reference has been prepared:

```bash
SIM_PY="$HOME/.cache/phasemend/venvs/sim/bin/python"
python3.10 tools/configure.py \
  --python "$SIM_PY" \
  --cuda-root "$HOME/.cache/phasemend-sdk/staging/usr/local/cuda-12.9" \
  --tensorrt-root "$HOME/.cache/phasemend-sdk/TensorRT-10.13.0.35"
python3.10 tools/build_controller.py --jobs 2
PHASEMEND_PYTHON="$SIM_PY" ./takeover/run.sh doctor
```

## Offline replay

Once the missing `data/reference/joint_reference_candidate.npz` and its `preflight.json` can be reproducibly generated, the simulation-only replay entry point is:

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

This does not enable real-robot transport. Preserve the command, generated run folder, logs, metrics, and input SHA256 for any reproduction report.

## Acceptance criteria

1. A clean Ubuntu 24.04 setup completes; record OS, driver, CUDA, TensorRT, and Python versions.
2. SONIC LFS assets and SDK checksums verify; the controller builds and `doctor` passes.
3. Motion provenance, preparation command, derived robot-reference checksum, and license are documented; every retargeted frame meets recorded feasibility thresholds.
4. The replay completes without timeout, frozen target, initialization failure, or safety abort; compare output metrics with the stage report.
5. Repeat successfully from a second clean checkout.

Until all criteria pass, status is **CMU source conversion verified; retargeting and end-to-end replay unverified**.

## Privacy

Do not commit `takeover/runtime.json`, user environment reports, raw motion datasets, model binaries, or run outputs. `.gitignore` excludes machine-local configuration and generated data. Current text files were scanned for local account names and workstation paths. Binary Office metadata and historical commits/PR references remain a separate audit scope; privacy cleanup is incomplete until they are reviewed and resolved.
