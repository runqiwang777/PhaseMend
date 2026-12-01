# Reproduction guide

## Scope and status

The repository contains PhaseMend controller/adapter modules, exploratory replay entry points, pinned Python dependency lists, and SDK setup tools. The 2026-11-24 result is an **offline replay**: SONIC initializes the G1 simulation, then a separate contact-phase inverse-dynamics QP tracks prerecorded human motion. It is not live camera-to-robot tracking or proof of full human/robot pose alignment.

The local package passed its 4,726-entry SHA256 manifest check and Python compileall. A clean-machine end-to-end GPU replay has **not** passed; external runtime and reference-data prerequisites are not all available in this repository. These checks do not establish a reproducible simulation.

## External components and licenses

Use Ubuntu 24.04 x86_64, a working NVIDIA driver/GPU, CUDA 12.9 runtime/development files, TensorRT 10.13.0.35, Git LFS, and Python 3.10.

SONIC is pinned to upstream commit `b042411fae38ee4d1af9aac82a37a1f8d14d6dd0` in [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl). The [pinned deployment guide](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/b042411fae38ee4d1af9aac82a37a1f8d14d6dd0/docs/source/getting_started/installation_deploy.md) describes setup. Fetch SONIC model files through Git LFS and follow separate upstream code/model licenses. NVIDIA SDK packages are fetched from NVIDIA using hashes in `tools/sdk_packages.json`; SDK binaries are not stored here.

The replay expects `human_motion/data/cmu13_30/human_skeleton_candidate.npz`. This binary and CMU ASF/AMC source files are not included. Obtain the motion source under its license and prepare the derived reference. The public tree still lacks a complete, license-reviewed ASF/AMC-to-reference preparation command, so a clean user cannot reproduce the reported trajectory from this repository alone.

## Setup

From the repository root on Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake curl git git-lfs python3.10 python3.10-venv ffmpeg libgl1 libegl1 libglfw3 libglib2.0-0 libz-dev
git lfs install

git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git takeover/vendor/sonic
git -C takeover/vendor/sonic checkout b042411fae38ee4d1af9aac82a37a1f8d14d6dd0
git -C takeover/vendor/sonic submodule update --init --recursive
git -C takeover/vendor/sonic lfs pull

python3.10 tools/setup_python.py sim --python "$(command -v python3.10)"
python3.10 tools/fetch_sdk.py --plan
python3.10 tools/fetch_sdk.py --sdk-dir "$HOME/.cache/phasemend-sdk"
```

Use a Linux-filesystem SDK directory such as `$HOME/.cache/phasemend-sdk`: extracting Debian packages under a Windows-mounted WSL drive may fail because that filesystem does not support the SDK's Unix symlinks. The SDK tool prints package sizes and checks SHA256; it does not install or replace the host GPU driver. Accept NVIDIA terms and ensure sufficient free space.

Configure/build after the reference is in place:

```bash
python3.10 tools/configure.py \
  --python "$PWD/.runtime/.venv_sim/bin/python" \
  --cuda-root "$HOME/.cache/phasemend-sdk/staging/usr/local/cuda-12.9" \
  --tensorrt-root "$HOME/.cache/phasemend-sdk/TensorRT-10.13.0.35"
python3.10 tools/build_controller.py --jobs 2
./takeover/run.sh doctor
```

Then run `experiments/run_wholebody_sonic_trial.py` with the exact arguments in the matching stage record. This entry point is simulation-only; do not use real-robot transport.

## Acceptance criteria

1. Install on clean Ubuntu 24.04 and record OS, driver, CUDA, TensorRT and Python versions.
2. Verify SONIC LFS assets and SDK hashes.
3. Obtain/derive the reference and record source/license provenance and SHA256.
4. Run initialization and replay; preserve command, logs, and metrics.
5. Confirm duration and no timeout, target freeze, initialization failure, or safety abort; compare metrics with the stage report.
6. Repeat from a second clean checkout.

Until then, status is **reproduction procedure prepared, clean replay unverified**.

## Privacy

The current `main` tree was scanned for workstation home paths, local account names, email patterns, and raw-run archives; none were found in the text-file scan. `.gitignore` excludes runtime configuration, vendor downloads, environment reports, reference arrays, and run outputs.

Earlier commits and merged PRs may retain old Git objects and cached views. The cleanup commit removes them from the current tree, not historical references. Full history removal requires a rewrite and GitHub-side cache/ref cleanup; this remains incomplete.
