# Reproduction guide

## Scope and status

This repository contains PhaseMend controller/adapter modules, exploratory replay entry points, pinned Python dependencies, and SDK setup tools. The experiment reported on 2026-11-24 is an **offline replay**: SONIC initializes the G1 simulation, then a separate contact-phase inverse-dynamics QP tracks a prerecorded human motion reference. It is not live camera-to-robot tracking or proof of full human/robot pose alignment.

The local development package passed its 4,726-entry SHA256 manifest check and Python compileall. A clean-machine end-to-end GPU replay has **not** passed; the external runtime/data prerequisites are not all available in this repository. Package integrity and syntax checks do not establish a reproducible simulation.

## External components and licenses

The run requires Ubuntu 24.04 x86_64, an NVIDIA GPU driver with CUDA support, CUDA 12.9 runtime/development files, TensorRT 10.13.0.35, Git LFS, and Python 3.10.

SONIC source is pinned to upstream commit `b042411fae38ee4d1af9aac82a37a1f8d14d6dd0` in [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl). Its deployment guide is [here](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/b042411fae38ee4d1af9aac82a37a1f8d14d6dd0/docs/source/getting_started/installation_deploy.md). Fetch SONIC model files through Git LFS and follow its separate code/model license terms. NVIDIA SDK packages are fetched from NVIDIA using the hashes in `tools/sdk_packages.json`; no SDK binaries are stored here.

The replay also expects the derived reference `human_motion/data/cmu13_30/human_skeleton_candidate.npz`. This binary and the source ASF/AMC files are not in this repository. Obtain the CMU motion source under its license and prepare the same derived reference before running. The current public tree does not yet contain a complete, license-reviewed ASF/AMC-to-reference preparation command, so a fresh user cannot reproduce the reported trajectory from this repository alone. Do not interpret the stage report as clean-install evidence.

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
python3.10 tools/fetch_sdk.py
```

The SDK tool prints exact download/unpacked sizes and checks SHA256 before extraction. It downloads TensorRT/CUDA components from NVIDIA; it does not install or replace the host GPU driver. The receiving machine must accept applicable NVIDIA terms and have sufficient free disk.

After obtaining the reference input, configure and build:

```bash
python3.10 tools/configure.py \
  --python "$PWD/.runtime/.venv_sim/bin/python" \
  --cuda-root "$PWD/.runtime/local-sdk/staging/usr/local/cuda-12.9" \
  --tensorrt-root "$PWD/.runtime/local-sdk/TensorRT-10.13.0.35"
python3.10 tools/build_controller.py --jobs 2
./takeover/run.sh doctor
```

Then run the checked-in exploratory trial entry point with its exact arguments from the matching stage record. Do not use real-robot transport for this simulation-only reproduction.

## Acceptance criteria

1. Run setup on a clean Ubuntu 24.04 machine and save exact OS, driver, CUDA, TensorRT, and Python versions.
2. Verify SONIC LFS assets and SDK hashes.
3. Generate or acquire the human reference and record source/license provenance plus SHA256.
4. Run initialization, then replay; preserve the command, logs, and output metrics.
5. Confirm expected trial duration and no timeout, target freeze, initialization failure, or safety abort; compare metrics to the stage report.
6. Re-run once from a second clean checkout.

Until these checks pass, status is **reproduction procedure prepared, clean replay unverified**.

## Privacy

The current `main` tree was scanned for workstation home paths, local account names, email patterns, and raw-run archive files; none were found in the text-file scan. `.gitignore` excludes runtime configuration, downloaded vendor trees, environment reports, reference arrays, and run outputs so machine-specific paths and personal inputs are not accidentally committed.

Earlier commits and merged pull requests may still retain old Git objects and cached views. The cleanup commit removes them from the current tree but does not erase those historical references. Full historical removal requires a history rewrite and GitHub-side cache/ref cleanup; this has not been completed.
