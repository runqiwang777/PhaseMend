# Reproduction status

## What is reproducible today

The repository records an exploratory offline 36-second replay, not a fully portable clean-room experiment. The published method used SONIC to initialize the G1 simulation and then a separate contact-phase inverse-dynamics QP to track a prerecorded, retargeted motion. It did not use live camera input.

A local package manifest and verification were checked on the development machine (4,726 file hashes matched), and the included Python sources passed compileall. These checks validate the local package integrity and syntax only. They are **not** a clean-machine GPU replay.

## Required external components

- Linux/Ubuntu environment and NVIDIA GPU driver with CUDA support.
- SONIC source at the exact upstream revision: `NVlabs/GR00T-WholeBodyControl`, commit `b042411fae38ee4d1af9aac82a37a1f8d14d6dd0`.
- NVIDIA TensorRT 10.13 for x86_64 desktop, obtained directly from NVIDIA under its terms; the archive is about 10 GB. SONIC's pinned installation guide also requires Git LFS and documents CUDA requirements.
- Python 3.10 for the existing simulation package; pinned Python dependencies are listed in `requirements-sim.lock.txt` when available in the release/package.
- Prerecorded CMU 13_30 motion and its retargeted G1 reference. The source dataset must be obtained under its own license and processed into the expected reference format.

Official upstream instructions: [SONIC deployment installation at the pinned commit](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/b042411fae38ee4d1af9aac82a37a1f8d14d6dd0/docs/source/getting_started/installation_deploy.md). SONIC code and model weights are governed by separate upstream licenses. Obtain required weights and SDK from their official sources; this repository does not redistribute those binary assets.

## Current blockers to one-command replay

This public tree does not include all material from the local development package: proprietary/third-party SDK and model assets, the retargeted reference NPZ, and the complete PhaseMend runtime package are not all available here. The local WSL check found the RTX 3060 GPU and Python 3.10 environment, but the expected TensorRT installation was not found and WSL user-session startup reported an error. Therefore an end-to-end replay could not be run in this check.

Do not treat the stage report's machine-specific run as a clean-install reproduction. A later reproducibility release must include (or provide license-compliant, checksum-pinned download/derivation steps for) every project source module and reference input, then pass a fresh Ubuntu environment install and replay with output metrics matching the report.

## Privacy maintenance

The current tree removes raw-run archives and known machine-bound scripts/evidence. A normal commit cannot erase already published Git objects or merged pull-request references. Historical cleanup therefore remains incomplete until old refs/objects and cached views are addressed through a repository history rewrite and, if needed, GitHub Support. No claim of complete historical erasure is made here.
