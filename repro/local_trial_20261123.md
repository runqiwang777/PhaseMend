# 2026-11-23 offline whole-body replay

This records the locally present inputs and outputs of the experiment. The motion is the prerecorded CMU 13_30 segment from 9.250 to 13.250 s, slowed 9 times and published at 50 Hz. SONIC initialized the simulated G1; a separate contact-phase QP followed the derived reference. It does not demonstrate live camera tracking or complete human–G1 alignment.

## Included files

- data/human/human_skeleton_candidate.npz: local derived CMU input.
- data/reference/joint_reference_candidate.npz: exact trial reference, original SHA256 9c743ac295844e2eda39778bb9bf0d82d1946919abfd6b8049881ec566c5736c.
- data/reference/preflight.json: actual preflight report with local paths sanitized. Original SHA256 c4ae02b301196cbb9783275e8170016ccbcee9408f84b00f4900a0aa9dd6cbeb. Feasible fraction 1.0, maximum leg segment error 4.437 degrees, maximum arm segment error 6.863 degrees, zero self collisions. This is a kinematic check.
- configs/pose_B_balanced_2cm.json: trial start pose.
- workspace/: all three session workers supported by the runner.
- third_party/sonic/g1/: 29-DoF body XML, 43-actuator scene XML and 65 meshes. The controller asserts nv==49 and nu==43.
- third_party/sonic/policy/release/: two locally installed ONNX models and observation configuration. Upstream SONIC source is fetched at commit b042411fae38ee4d1af9aac82a37a1f8d14d6dd0 using the reproduction guide. Upstream license is included.
- evidence/2026-11-23/: case, input stream, preflight limits, result, review, frame and video. The large physics sim.jsonl is omitted at the owner's request.

The case records 10% lower-body/root/feet/torso scale, 12% left arm and 10% right arm, 9x slowdown, 50 Hz operator updates, human_reference mode, and overlay gain 1.0. The single-run guard review passed. Session result says verified=false, final_editor_state=automatic, and zero measured reference edit, so this run does not prove live intervention.

## Parameter-equivalent launch

The original shell history is absent from the trial folder. This portable command is reconstructed from case.json, the output directory name and runner argument parsing; it is not a verbatim shell-history record.

    export PHASEMEND_WORKSPACE="$PWD/workspace"
    export PHASEMEND_REFERENCE_DIR="$PWD/data/reference"
    export PHASEMEND_CONTACT_QP_GAIT=1
    export PHASEMEND_ARM_SCALE=0.12
    export PHASEMEND_SWING_HEIGHT_GAIN=2.0
    export PHASEMEND_PYTHON="$HOME/.cache/phasemend/venvs/sim/bin/python"
    export PYTHONPATH="takeover:human_motion/scripts"
    export MUJOCO_GL=egl
    "$PHASEMEND_PYTHON" experiments/run_wholebody_sonic_trial.py \
      0.10 9 0.70 0.15 0.02 human_reference 1.0 \
      swinggain200_simclock_20261123 1.0

The nominal slowed source segment lasts 36 seconds. The recorded session has about 101.6 seconds of active wall time and real-time factor about 0.445. A clean Linux replay has not been verified from this package.

## Local packaging-time environment

Observed locally: Python 3.10.22, MuJoCo 3.3.7, OSQP 1.1.3, NumPy 1.26.4, SciPy 1.15.3, PyTorch 2.6.0+cpu, CUDA SDK 12.9, TensorRT 10.13.0.35 and NVIDIA GeForce RTX 3060 Laptop GPU. These are packaging-time observations, not proof of exact historical versions for the 2026-11-23 run. See requirements-sim.lock.txt, human_motion/requirements.lock.txt and tools/sdk_packages.json.
