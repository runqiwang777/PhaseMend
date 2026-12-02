# PhaseMend

**Phase-Aligned Online Motion Editing for Humanoid Tracking**  
支持实时介入编辑的人形机器人全身动作追踪

PhaseMend studies how to edit future humanoid motion while a robot is tracking a reference, with phase-aligned handover and continuity constraints.

## Current evidence

The latest checked-in experiment is an exploratory offline replay from 2026-11-24. SONIC initializes the simulated G1; tracking during the replay uses a separate contact-phase inverse-dynamics QP. This is **not** live camera-to-robot tracking and does not demonstrate full human/robot pose alignment.

The experiment used prerecorded motion and locally installed SONIC/TensorRT assets. A clean-machine end-to-end replay has **not** been verified from this repository. See [reproduction status and setup](repro/README.md) before relying on the results.

## Reproduction

- Start with [repro/README.md](repro/README.md) for pinned setup and [the local trial record](repro/local_trial_20261123.md) for the included reference, model assets, command, and results.
- Review [weekly plan](docs/weekly-plan.md) and [stage report](reports/2026-11-24/wholebody-alignment-stage.md).

## Privacy

The current repository tree is being cleaned of workstation-specific paths and raw run archives. Historical commits and merged pull requests may still retain earlier objects; see the repository maintenance note in the reproduction guide.
