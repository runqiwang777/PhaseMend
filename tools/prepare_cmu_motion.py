"""Convert one CMU ASF/AMC motion clip to PhaseMend's human skeleton NPZ."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def parse_asf(path: Path):
    bones, parents = {}, {}
    block = None
    in_hierarchy = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.strip().split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0] == ":hierarchy":
            in_hierarchy = True
            continue
        if in_hierarchy:
            if fields[0] not in ("begin", "end"):
                for child in fields[1:]:
                    parents[child] = fields[0]
            continue
        if fields[0] == "begin":
            block = {}
            continue
        if block is not None:
            if fields[0] == "end":
                if "name" not in block:
                    raise ValueError("ASF bone block has no name")
                bones[block["name"]] = block
                block = None
            elif fields[0] == "name":
                block["name"] = fields[1]
            elif fields[0] in ("direction", "axis"):
                block[fields[0]] = list(map(float, fields[1:4]))
            elif fields[0] == "length":
                block["length"] = float(fields[1])
            elif fields[0] == "dof":
                block["dof"] = fields[1:]
    if block is not None or not bones or set(bones) - set(parents):
        raise ValueError("Invalid or incomplete ASF bone hierarchy")
    return bones, parents


def parse_amc(path: Path):
    frames, numbers, frame = [], [], None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.strip().split()
        if not fields or fields[0].startswith(("#", ":")):
            continue
        if len(fields) == 1 and fields[0].isdigit():
            if frame is not None:
                frames.append(frame)
            frame = {}
            numbers.append(int(fields[0]))
        elif frame is not None:
            if fields[0] in frame:
                raise ValueError(f"Duplicate AMC bone record: {fields[0]}")
            frame[fields[0]] = np.asarray(fields[1:], dtype=float)
    if frame is not None:
        frames.append(frame)
    if not frames or len(frames) != len(numbers) or np.any(np.diff(numbers) != 1):
        raise ValueError("AMC frame numbers must be non-empty and consecutive")
    return frames


def convert(asf: Path, amc: Path, output: Path, sample_rate: float, scale: float):
    bones, parents = parse_asf(asf)
    frames = parse_amc(amc)
    transform = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    names = ["root"] + list(bones)
    index = {name: i for i, name in enumerate(names)}
    edges = np.array([[index[parents[name]], index[name]] for name in bones], dtype=int)
    positions = np.zeros((len(frames), len(names), 3), dtype=float)
    rotations = np.zeros((len(frames), len(names), 3, 3), dtype=float)
    raw_knees = []
    axes = {name: Rotation.from_euler("xyz", bone["axis"], degrees=True).as_matrix()
            for name, bone in bones.items()}

    for frame_i, frame in enumerate(frames):
        if "root" not in frame:
            raise ValueError(f"AMC frame {frame_i} has no root record")
        pos = {"root": frame["root"][:3] * scale}
        rot = {"root": Rotation.from_euler("xyz", frame["root"][3:], degrees=True).as_matrix()}
        pending = set(bones)
        while pending:
            progressed = False
            for name in list(pending):
                parent = parents[name]
                if parent not in rot:
                    continue
                bone = bones[name]
                angles = np.zeros(3)
                for channel, value in zip(bone.get("dof", []), frame.get(name, [])):
                    axis = "xyz".index(channel[1])
                    angles[axis] = value
                basis = axes[name]
                local = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
                rot[name] = rot[parent] @ basis @ local @ basis.T
                direction = np.asarray(bone["direction"], dtype=float)
                norm = np.linalg.norm(direction)
                if abs(norm - 1.) >= 2e-5:
                    raise ValueError(f"ASF direction for {name} is not unit length")
                pos[name] = pos[parent] + rot[name] @ (direction / norm * bone["length"] * scale)
                pending.remove(name)
                progressed = True
            if not progressed:
                raise ValueError("ASF hierarchy has a missing or disconnected parent")
        for name in names:
            positions[frame_i, index[name]] = transform @ pos[name]
            rotations[frame_i, index[name]] = transform @ rot[name] @ transform.T
        if "ltibia" not in frame or "rtibia" not in frame:
            raise ValueError("CMU 13_30 clip must contain left and right tibia channels")
        raw_knees.append([float(frame["ltibia"][0]), float(frame["rtibia"][0])])

    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError("Converted motion contains non-finite values")
    orth_error = float(np.max(np.abs(rotations @ rotations.transpose(0, 1, 3, 2) - np.eye(3))))
    if orth_error > 1e-8:
        raise ValueError(f"Converted rotations are not orthogonal: {orth_error}")
    bone_errors = [np.max(np.abs(
        np.linalg.norm(positions[:, index[name]] - positions[:, index[parents[name]]], axis=1)
        - bones[name]["length"] * scale)) for name in bones]
    max_bone_error = float(max(bone_errors))
    if max_bone_error > 1e-7:
        raise ValueError(f"Bone-length verification failed: {max_bone_error} m")

    t = np.arange(len(frames), dtype=float) / sample_rate
    floor = np.min(positions[:, [index["lfoot"], index["rfoot"]], 2], axis=1)
    summary = {
        "status": "human_input_candidate_only",
        "frames": len(frames), "duration_s": len(frames) / sample_rate,
        "assumed_sample_rate_hz": sample_rate,
        "meters_per_source_unit": scale,
        "bone_count": len(bones),
        "max_bone_length_error_m": max_bone_error,
        "rotation_orthogonality_verified": orth_error <= 1e-8,
        "root_height_range_m": [float(positions[:, 0, 2].min()), float(positions[:, 0, 2].max())],
        "root_above_lowest_foot_range_m": [float((positions[:, 0, 2] - floor).min()),
                                            float((positions[:, 0, 2] - floor).max())],
        "knee_channel_deg_ranges": np.ptp(np.asarray(raw_knees), axis=0).tolist(),
        "coordinate_contract": "x=source Z forward, y=source X anatomical left at rest, z=source Y up",
        "source_files": [asf.name, amc.name],
        "license_note": "Use only with the CMU motion data license and attribution; see THIRD_PARTY_NOTICES.md.",
        "limitations": "Source-only human skeleton. No robot mapping, camera timestamps, optical confidence, or finger tracking.",
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "human_skeleton_candidate.npz", t=t, p_world_m=positions,
                        rot_world=rotations, joint_names=np.asarray(names), edges=edges,
                        knee_channels_deg=np.asarray(raw_knees))
    (output / "geometry_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asf", type=Path, required=True, help="CMU ASF skeleton file")
    parser.add_argument("--amc", type=Path, required=True, help="matching CMU AMC motion file")
    parser.add_argument("--output", type=Path, required=True, help="output directory")
    parser.add_argument("--sample-rate", type=float, default=120.)
    parser.add_argument("--meters-per-source-unit", type=float, default=0.0254 / 0.45)
    args = parser.parse_args()
    if args.sample_rate <= 0 or args.meters_per_source_unit <= 0:
        parser.error("sample rate and meters-per-source-unit must be positive")
    print(json.dumps(convert(args.asf, args.amc, args.output, args.sample_rate,
                             args.meters_per_source_unit), indent=2))


if __name__ == "__main__":
    main()

