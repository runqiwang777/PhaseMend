"""Offline whole-body human-to-G1 pose fit with planted-foot constraints.

This is a kinematic preflight. It does not send commands to SONIC.
Run under the project's MuJoCo environment in WSL.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'human_motion' / 'scripts'))
from parameter_adapter import ParameterAdapter  # noqa: E402

NPZ = None
OUT = None
ANCHOR_CONFIG = ROOT / 'configs/g1_reference_anchor.json'
WRIST_TASK_WEIGHT = float(os.environ.get('PHASEMEND_WRIST_TASK_WEIGHT', '25'))
ARM_DIRECTION_TASK_WEIGHT = float(os.environ.get('PHASEMEND_ARM_DIRECTION_TASK_WEIGHT', '4'))
ARM_POSTURE_TASK_WEIGHT = float(os.environ.get('PHASEMEND_ARM_POSTURE_TASK_WEIGHT', '0'))
LOWER_DIRECTION_TOLERANCE_RAD = np.deg2rad(float(os.environ.get('PHASEMEND_LOWER_DIRECTION_TOLERANCE_DEG', '5')))
LOWER_DIRECTION_OPT_TOLERANCE_RAD = np.deg2rad(float(os.environ.get('PHASEMEND_LOWER_DIRECTION_OPT_TOLERANCE_DEG', '4')))
LOWER_DIRECTION_TASK_WEIGHT = float(os.environ.get('PHASEMEND_LOWER_DIRECTION_TASK_WEIGHT', '1.0'))
FOOT_POSITION_TOLERANCE_M = float(os.environ.get('PHASEMEND_FOOT_POSITION_TOLERANCE_M', '0.005'))
FOOT_ORIENTATION_TOLERANCE_RAD = np.deg2rad(float(os.environ.get('PHASEMEND_FOOT_ORIENTATION_TOLERANCE_DEG', '3')))
TORSO_ORIENTATION_TOLERANCE_RAD = np.deg2rad(float(os.environ.get('PHASEMEND_TORSO_ORIENTATION_TOLERANCE_DEG', '3')))

SIDES = ('left', 'right')
HUMAN_PAIRS = {
    'left': [('lhipjoint', 'lfemur'), ('lfemur', 'ltibia'), ('ltibia', 'lfoot')],
    'right': [('rhipjoint', 'rfemur'), ('rfemur', 'rtibia'), ('rtibia', 'rfoot')],
}
ROBOT_PAIRS = {
    'left': [('left_hip_pitch_link', 'left_knee_link'),
             ('left_knee_link', 'left_ankle_pitch_link'),
             ('left_ankle_roll_link', None)],
    'right': [('right_hip_pitch_link', 'right_knee_link'),
              ('right_knee_link', 'right_ankle_pitch_link'),
              ('right_ankle_roll_link', None)],
}
ARM_HUMAN = {'left': [('lclavicle', 'lhumerus'), ('lhumerus', 'lradius')],
             'right': [('rclavicle', 'rhumerus'), ('rhumerus', 'rradius')]}


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-8:
        raise ValueError('degenerate source or model bone')
    return v / n


def delta_rotation(v0, v1):
    """Smallest 3-D rotation taking unit v0 to unit v1."""
    a, b = unit(v0), unit(v1)
    c = np.cross(a, b)
    s = float(np.linalg.norm(c))
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if s < 1e-10:
        if d > 0:
            return Rotation.identity()
        axis = np.cross(a, np.array([1., 0., 0.]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0., 1., 0.]))
        return Rotation.from_rotvec(unit(axis) * np.pi)
    return Rotation.from_rotvec(c / s * np.arctan2(s, d))


def slerp_delta(v0, v1, amount):
    return Rotation.from_rotvec(delta_rotation(v0, v1).as_rotvec() * amount)


def quat_wxyz(rot):
    x, y, z, w = rot.as_quat()
    return np.array([w, x, y, z])


def human_bones(points, rotations, ix, root_ix, thorax_ix):
    root_r = rotations[root_ix]
    thorax_r = rotations[thorax_ix]
    lower = {}
    arms = {}
    for side in SIDES:
        prefix = 'l' if side == 'left' else 'r'
        lower[side] = [unit(root_r.T @ (points[ix[b]] - points[ix[a]]))
                       for a, b in HUMAN_PAIRS[side]]
        arms[side] = [unit(thorax_r.T @ (points[ix[b]] - points[ix[a]]))
                      for a, b in ARM_HUMAN[side]]
    torso_rel = Rotation.from_matrix(root_r.T @ thorax_r)
    hands = {}
    for side in SIDES:
        prefix = 'l' if side == 'left' else 'r'
        hands[side] = thorax_r.T @ (points[ix[prefix + 'radius']] - points[thorax_ix])
    return lower, arms, torso_rel, hands


class WholeBodyFit:
    def __init__(self, base_q, human_anchor, measured_hand_qpos, morphology=0.70, arm_morphology=0.70, support=True):
        self.adapter = ParameterAdapter()
        self.m = self.adapter.model
        self.d = self.adapter.data
        self.a = self.adapter
        self.nonreference_qpos = np.setdiff1d(np.arange(7, self.m.nq), self.a.addresses)
        self.measured_hand_qpos = np.asarray(measured_hand_qpos, float)
        self.base_q = np.asarray(base_q, float)
        self.morphology = morphology
        self.arm_morphology = arm_morphology
        self.support = support
        self.pelvis = self.m.body('pelvis').id
        self.torso = self.m.body('torso_link').id
        self.feet = [self.m.body(s + '_ankle_roll_link').id for s in SIDES]
        collision_pair_names = [
            (side + '_hip_roll_link', side + '_wrist_yaw_link') for side in SIDES
        ]
        for side in SIDES:
            hand_body_names = [self.m.body(i).name for i in range(self.m.nbody)
                               if self.m.body(i).name.startswith(side + '_hand_')]
            collision_pair_names.extend((side + '_hip_roll_link', name)
                                        for name in hand_body_names)
        def body_group(name):
            root = self.m.body(name).id
            group = []
            for body in range(self.m.nbody):
                current = body
                while current != 0 and current != root:
                    current = int(self.m.body_parentid[current])
                if current == root:
                    group.append(body)
            return group
        collision_pairs = set()
        for name_a, name_b in collision_pair_names:
            for body_a in body_group(name_a):
                for body_b in body_group(name_b):
                    if body_a != body_b:
                        collision_pairs.add(tuple(sorted((body_a, body_b))))
        self.collision_body_pairs = sorted(collision_pairs)
        self.collision_body_pair_set = set(self.collision_body_pairs)
        self.collision_clearance_m = float(os.environ.get('PHASEMEND_COLLISION_CLEARANCE_M', '0.0'))
        self.collision_task_weight = float(os.environ.get('PHASEMEND_COLLISION_TASK_WEIGHT', '250'))
        self.links = {
            side: [(self.m.body(a).id, self.m.body(b).id if b else None)
                   for a, b in ROBOT_PAIRS[side]] for side in SIDES
        }
        self.arms = {
            side: [self.m.body(side + '_shoulder_pitch_link').id,
                   self.m.body(side + '_elbow_link').id,
                   self.m.body(side + '_wrist_roll_link').id]
            for side in SIDES
        }
        self.ankle_base = {}
        self.human0 = human_anchor
        self._set_config(self.base_q, np.array([0., 0., .8]), Rotation.identity())
        self.foot_pos0 = self.d.xpos[self.feet].copy()
        self.foot_rot0 = self.d.xmat[self.feet].reshape(2, 3, 3).copy()
        self.human_foot_pos0 = np.asarray(human_anchor[4], float)
        self.human_foot_rot0 = [Rotation.from_matrix(x) for x in human_anchor[5]]
        self.root_pos0 = self.d.qpos[:3].copy()
        self.root_rot0 = Rotation.from_quat([0., 0., 0., 1.])
        self.baseline_contact_depths = {}
        for c in self.d.contact:
            if self.m.geom_bodyid[c.geom1] != 0 and self.m.geom_bodyid[c.geom2] != 0:
                pair = tuple(sorted((int(c.geom1), int(c.geom2))))
                self.baseline_contact_depths[pair] = min(
                    self.baseline_contact_depths.get(pair, 0.), float(c.dist))
        self.baseline_body_pair_depths = []
        for body_a, body_b in self.collision_body_pairs:
            distances = []
            for c in self.d.contact:
                contact_a = int(self.m.geom_bodyid[c.geom1])
                contact_b = int(self.m.geom_bodyid[c.geom2])
                if ((contact_a == body_a and contact_b == body_b)
                        or (contact_a == body_b and contact_b == body_a)):
                    distances.append(float(c.dist))
            self.baseline_body_pair_depths.append(min(distances) if distances else 0.0)
        self.robot_lower0, self.robot_arms0, self.robot_torso_rel0, self.robot_hands0 = self.robot_features()
        self.human_lower0, self.human_arms0, self.human_torso_rel0, self.human_hands0 = human_anchor[:4]

    def _set_config(self, q, root_pos, root_rot):
        self.d.qpos[:3] = np.asarray(root_pos, float)
        self.d.qpos[3:7] = quat_wxyz(root_rot)
        self.d.qpos[self.a.addresses] = q
        self.d.qpos[self.nonreference_qpos] = self.measured_hand_qpos
        mujoco.mj_forward(self.m, self.d)

    def robot_features(self):
        pelvis_r = self.d.xmat[self.pelvis].reshape(3, 3)
        torso_r = self.d.xmat[self.torso].reshape(3, 3)
        lower, arms, hands = {}, {}, {}
        for side in SIDES:
            vectors = []
            for b0, b1 in self.links[side]:
                if b1 is None:
                    # The ankle-roll frame x-axis is the G1 foot-forward axis.
                    vec = self.d.xmat[b0].reshape(3, 3)[:, 0]
                else:
                    vec = self.d.xpos[b1] - self.d.xpos[b0]
                vectors.append(unit(pelvis_r.T @ vec))
            lower[side] = vectors
            b0, b1, b2 = self.arms[side]
            arms[side] = [unit(torso_r.T @ (self.d.xpos[b1] - self.d.xpos[b0])),
                          unit(torso_r.T @ (self.d.xpos[b2] - self.d.xpos[b1]))]
            hands[side] = torso_r.T @ (self.d.xpos[b2] - self.d.xpos[self.torso])
        torso_rel = Rotation.from_matrix(pelvis_r.T @ torso_r)
        return lower, arms, torso_rel, hands

    def targets(self, frame, scale):
        if isinstance(scale, dict):
            lower_scale = float(scale.get('lower', 0.0))
            arm_scale = float(scale.get('arms', lower_scale))
            arm_scale_by_side = {side: float(scale.get('arms_' + side, arm_scale)) for side in SIDES}
            torso_scale = float(scale.get('torso', lower_scale))
            root_scale = float(scale.get('root', lower_scale))
            foot_scale = float(scale.get('feet', lower_scale))
        else:
            lower_scale = arm_scale = torso_scale = root_scale = foot_scale = float(scale)
            arm_scale_by_side = {side: arm_scale for side in SIDES}
        lower_h, arms_h, torso_h, hands_h = frame['features']
        lower_t, arms_t, hands_t = {}, {}, {}
        for side in SIDES:
            side_arm_scale = arm_scale_by_side[side]
            lower_t[side] = [slerp_delta(h0, h, lower_scale).apply(r0)
                             for h0, h, r0 in zip(self.human_lower0[side], lower_h[side], self.robot_lower0[side])]
            arms_t[side] = [slerp_delta(h0, h, side_arm_scale).apply(r0)
                            for h0, h, r0 in zip(self.human_arms0[side], arms_h[side], self.robot_arms0[side])]
            hands_t[side] = (self.robot_hands0[side] + self.arm_morphology * side_arm_scale
                             * (hands_h[side] - self.human_hands0[side]))
        torso_delta = torso_h * self.human_torso_rel0.inv()
        torso_t = (Rotation.from_rotvec(torso_delta.as_rotvec() * torso_scale) * self.robot_torso_rel0)
        root_delta = frame['root_rot'] * frame['root_rot0'].inv()
        root_t = Rotation.from_rotvec(root_delta.as_rotvec() * root_scale) * self.root_rot0
        world_map = self.root_rot0 * frame['root_rot0'].inv()
        root_p = self.root_pos0 + self.morphology * root_scale * world_map.apply(frame['root_pos'] - frame['root_pos0'])
        human_foot_pos = np.asarray(frame['foot_pos'], float)
        foot_p = self.foot_pos0 + self.morphology * foot_scale * world_map.apply(human_foot_pos - self.human_foot_pos0)
        foot_r = []
        for side_i in range(2):
            delta = frame['foot_rot'][side_i] * frame['foot_rot0'][side_i].inv()
            foot_r.append(Rotation.from_matrix(self.foot_rot0[side_i])
                          * Rotation.from_rotvec(delta.as_rotvec() * foot_scale))
        return lower_t, arms_t, torso_t, hands_t, root_p, root_t, foot_p, np.stack([x.as_matrix() for x in foot_r])

    def measure(self, q, root_p, root_r):
        self._set_config(q, root_p, root_r)
        lower, arms, torso, hands = self.robot_features()
        foot_pos = self.d.xpos[self.feet].copy()
        foot_rot = self.d.xmat[self.feet].reshape(2, 3, 3).copy()
        return lower, arms, torso, hands, foot_pos, foot_rot

    def fit_frame(self, target, seed, previous=None, root_previous=None, max_nfev=60):
        lower_t, arms_t, torso_t, hands_t, root_p, root_r, foot_p_t, foot_r_t = target
        root_p_nominal = np.asarray(root_p, float).copy()
        root_slack_tol_m = float(os.environ.get('PHASEMEND_ROOT_SLACK_TOL_M', '0.01'))
        root_slack_limit_m = float(os.environ.get('PHASEMEND_ROOT_SLACK_LIMIT_M', '0.02'))
        if root_slack_tol_m <= 0 or not 0.0 <= root_slack_limit_m <= 0.05:
            raise ValueError('Invalid root slack tolerance or bound')
        root_previous = np.zeros(3) if root_previous is None else np.asarray(root_previous, float)
        q = np.clip(np.asarray(seed, float).copy(), self.a.lower + 1e-6, self.a.upper - 1e-6)
        previous = q.copy() if previous is None else np.asarray(previous, float)
        lower_idx = np.arange(15)  # legs + waist
        arm_idx = np.arange(15, 29)

        def lower_residual(x):
            q[lower_idx] = x[:len(lower_idx)]
            root_delta = x[len(lower_idx):]
            root_p = root_p_nominal + root_delta
            lower, _, torso, _, foot_p, foot_rot = self.measure(q, root_p, root_r)
            foot_xyz = np.linalg.norm(foot_p - foot_p_t, axis=1)
            foot_ang = np.array([
                np.linalg.norm(Rotation.from_matrix(foot_r_t[i].T @ foot_rot[i]).as_rotvec())
                for i in range(2)])
            parts = []
            if self.support:
                parts.extend([foot_xyz / FOOT_POSITION_TOLERANCE_M, foot_ang / FOOT_ORIENTATION_TOLERANCE_RAD])
            for side in SIDES:
                for got, want in zip(lower[side], lower_t[side]):
                    parts.append(LOWER_DIRECTION_TASK_WEIGHT * np.cross(got, want) / np.sin(LOWER_DIRECTION_OPT_TOLERANCE_RAD))
            parts.append((torso_t.inv() * torso).as_rotvec() / TORSO_ORIENTATION_TOLERANCE_RAD)
            parts.append(.035 * (x[:len(lower_idx)] - previous[lower_idx]))
            parts.append(.002 * (x[:len(lower_idx)] - self.base_q[lower_idx]))
            parts.append(root_delta / root_slack_tol_m)
            parts.append(.25 * (root_delta - root_previous) / root_slack_tol_m)
            return np.concatenate([np.atleast_1d(part) for part in parts])

        lower_x0 = np.r_[q[lower_idx], np.clip(root_previous, -root_slack_limit_m, root_slack_limit_m)]
        lower_lb = np.r_[self.a.lower[lower_idx], np.full(3, -root_slack_limit_m)]
        lower_ub = np.r_[self.a.upper[lower_idx], np.full(3, root_slack_limit_m)]
        lower_result = least_squares(
            lower_residual, lower_x0,
            bounds=(lower_lb, lower_ub),
            max_nfev=max_nfev, x_scale='jac', ftol=2e-5, xtol=2e-5, gtol=2e-5)
        q[lower_idx] = lower_result.x[:len(lower_idx)]
        root_delta = lower_result.x[len(lower_idx):]
        root_p = root_p_nominal + root_delta

        def arm_residual(x):
            q[arm_idx] = x
            _, arms, _, hands, _, _ = self.measure(q, root_p, root_r)
            parts = []
            for side in SIDES:
                for got, want in zip(arms[side], arms_t[side]):
                    parts.append(ARM_DIRECTION_TASK_WEIGHT * np.cross(got, want))
                parts.append(WRIST_TASK_WEIGHT * (hands[side] - hands_t[side]))
            parts.append(.035 * (x - previous[arm_idx]))
            parts.append(.002 * (x - self.base_q[arm_idx]))
            # Bias redundant arm IK solutions toward the captured stance branch.
            parts.append(ARM_POSTURE_TASK_WEIGHT * (x - self.base_q[arm_idx]))
            pair_distances = {pair: [] for pair in self.collision_body_pairs}
            for contact in self.d.contact:
                contact_a = int(self.m.geom_bodyid[contact.geom1])
                contact_b = int(self.m.geom_bodyid[contact.geom2])
                if contact_a == 0 or contact_b == 0:
                    continue
                pair = tuple(sorted((contact_a, contact_b)))
                if pair in self.collision_body_pair_set:
                    pair_distances[pair].append(float(contact.dist))
            collision_distances = []
            for pair in self.collision_body_pairs:
                distances = pair_distances[pair]
                nearest = min(distances) if distances else float('inf')
                violation = max(0.0, self.collision_clearance_m - nearest) if np.isfinite(nearest) else 0.0
                collision_distances.append(self.collision_task_weight * violation)
            parts.extend(collision_distances)
            return np.concatenate([np.atleast_1d(part) for part in parts])

        arm_result = least_squares(
            arm_residual, q[arm_idx],
            bounds=(self.a.lower[arm_idx], self.a.upper[arm_idx]),
            max_nfev=max_nfev, x_scale='jac', ftol=2e-5, xtol=2e-5, gtol=2e-5)
        q[arm_idx] = arm_result.x

        lower, arms, torso, hands, foot_p, foot_rot = self.measure(q, root_p, root_r)
        foot_xyz = np.linalg.norm(foot_p - foot_p_t, axis=1)
        foot_ang = np.array([
            np.linalg.norm(Rotation.from_matrix(foot_r_t[i].T @ foot_rot[i]).as_rotvec())
            for i in range(2)])
        lower_err, arm_err = [], []
        hand_xyz = {}
        for side in SIDES:
            lower_err.extend([float(np.rad2deg(np.arccos(np.clip(np.dot(g, w), -1., 1.))))
                              for g, w in zip(lower[side], lower_t[side])])
            arm_err.extend([float(np.rad2deg(np.arccos(np.clip(np.dot(g, w), -1., 1.))))
                            for g, w in zip(arms[side], arms_t[side])])
            hand_xyz[side] = float(np.linalg.norm(hands[side] - hands_t[side]))
        torso_err = float(np.linalg.norm((torso_t.inv() * torso).as_rotvec()))
        self._set_config(q, root_p, root_r)
        min_self_sep = float('inf')
        contacts = []
        for c in self.d.contact:
            b1, b2 = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            if b1 == 0 or b2 == 0:
                continue
            pair = tuple(sorted((int(c.geom1), int(c.geom2))))
            min_self_sep = min(min_self_sep, float(c.dist))
            baseline_depth = self.baseline_contact_depths.get(pair, 0.)
            if c.dist < self.collision_clearance_m:
                contacts.append({
                    'body1': self.m.body(b1).name, 'body2': self.m.body(b2).name,
                    'distance_m': float(c.dist), 'baseline_distance_m': float(baseline_depth),
                })
        return q, {
            'optimizer_success': bool(lower_result.success and arm_result.success),
            'optimizer_message': f'lower: {lower_result.message}; arms: {arm_result.message}',
            'optimizer_cost': float(lower_result.cost + arm_result.cost),
            'optimizer_optimality': float(max(lower_result.optimality, arm_result.optimality)),
            'nfev': int(lower_result.nfev + arm_result.nfev),
            'lower_optimizer_nfev': int(lower_result.nfev),
            'arm_optimizer_nfev': int(arm_result.nfev),
            'max_leg_segment_error_deg': max(lower_err), 'leg_segment_errors_deg': lower_err,
            'max_arm_segment_error_deg': max(arm_err), 'arm_segment_errors_deg': arm_err,
            'torso_orientation_error_deg': float(np.rad2deg(torso_err)),
            'foot_position_error_m': foot_xyz.tolist(),
            'foot_orientation_error_deg': np.rad2deg(foot_ang).tolist(),
            'hand_position_error_m': hand_xyz,
            'root_target_nominal_xyz_m': root_p_nominal.tolist(),
            'root_correction_xyz_m': root_delta.tolist(),
            'root_correction_norm_m': float(np.linalg.norm(root_delta)),
            'root_target_quat_xyzw': root_r.as_quat().tolist(),
            'root_target_xyz_m': root_p.tolist(), 'root_target_z_m': float(root_p[2]),
            'root_target_rpy_deg': root_r.as_euler('xyz', degrees=True).tolist(),
            'max_joint_step_deg': float(np.rad2deg(np.max(np.abs(q - previous)))),
            'self_collision_penetrations': contacts,
            'min_nonfloor_contact_dist_m': None if min_self_sep == float('inf') else min_self_sep,
            'joint_limits_ok': bool(np.all(q >= self.a.lower - 1e-7) and np.all(q <= self.a.upper + 1e-7)),
            'feasible': bool(max(foot_xyz) <= FOOT_POSITION_TOLERANCE_M and max(foot_ang) <= FOOT_ORIENTATION_TOLERANCE_RAD
                             and max(lower_err) <= np.rad2deg(LOWER_DIRECTION_TOLERANCE_RAD) and max(arm_err) <= 7.0
                             and max(hand_xyz.values()) <= .025
                             and torso_err <= TORSO_ORIENTATION_TOLERANCE_RAD
                             and not contacts and np.all(q >= self.a.lower - 1e-7)
                             and np.all(q <= self.a.upper + 1e-7)),
            'q': q.tolist(),
        }


def main():
    global OUT, NPZ, ANCHOR_CONFIG
    global WRIST_TASK_WEIGHT, ARM_DIRECTION_TASK_WEIGHT, ARM_POSTURE_TASK_WEIGHT
    global LOWER_DIRECTION_TOLERANCE_RAD, LOWER_DIRECTION_OPT_TOLERANCE_RAD
    global LOWER_DIRECTION_TASK_WEIGHT, FOOT_POSITION_TOLERANCE_M
    global FOOT_ORIENTATION_TOLERANCE_RAD, TORSO_ORIENTATION_TOLERANCE_RAD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--anchor-config', type=Path, default=ANCHOR_CONFIG)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lower-scale', type=float, default=0.10)
    parser.add_argument('--arm-grid', default='1.0,0.75,0.5,0.35,0.25,0.18,0.12,0.08,0.05,0.0')
    parser.add_argument('--arm-scale-left', type=float, default=0.12)
    parser.add_argument('--arm-scale-right', type=float, default=0.10)
    parser.add_argument('--feet-scale', type=float, default=None)
    parser.add_argument('--torso-scale', type=float, default=None)
    parser.add_argument('--root-scale', type=float, default=None)
    parser.add_argument('--root-slack-limit-m', type=float, default=0.05)
    parser.add_argument('--foot-position-tolerance-m', type=float, default=0.003)
    parser.add_argument('--foot-orientation-tolerance-deg', type=float, default=3.0)
    parser.add_argument('--lower-direction-tolerance-deg', type=float, default=5.0)
    parser.add_argument('--lower-direction-opt-tolerance-deg', type=float, default=4.0)
    parser.add_argument('--lower-direction-task-weight', type=float, default=1.0)
    parser.add_argument('--arm-direction-task-weight', type=float, default=4.0)
    parser.add_argument('--wrist-task-weight', type=float, default=25.0)
    parser.add_argument('--arm-posture-task-weight', type=float, default=0.0)
    parser.add_argument('--collision-clearance-m', type=float, default=0.0)
    parser.add_argument('--collision-task-weight', type=float, default=250.0)
    parser.add_argument('--torso-orientation-tolerance-deg', type=float, default=3.0)
    parser.add_argument('--start-time', type=float, default=9.25)
    parser.add_argument('--end-time', type=float, default=13.25)
    parser.add_argument('--playback-slowdown', type=float, default=9.0)
    parser.add_argument('--max-nfev', type=int, default=500)
    args = parser.parse_args()

    NPZ = args.motion.expanduser().resolve()
    ANCHOR_CONFIG = args.anchor_config.expanduser().resolve()
    OUT = args.output.expanduser().resolve()
    if not NPZ.is_file():
        parser.error('motion input does not exist: %s' % NPZ)
    if not ANCHOR_CONFIG.is_file():
        parser.error('anchor config does not exist: %s' % ANCHOR_CONFIG)
    lower_scale = args.lower_scale
    arm_grid = [float(x) for x in args.arm_grid.split(',') if x.strip()]
    if not 0.0 <= lower_scale <= 1.0 or not arm_grid or any(not 0.0 <= x <= 1.0 for x in arm_grid):
        parser.error('part scales must be in [0, 1]')
    WRIST_TASK_WEIGHT = args.wrist_task_weight
    ARM_DIRECTION_TASK_WEIGHT = args.arm_direction_task_weight
    ARM_POSTURE_TASK_WEIGHT = args.arm_posture_task_weight
    LOWER_DIRECTION_TOLERANCE_RAD = np.deg2rad(args.lower_direction_tolerance_deg)
    LOWER_DIRECTION_OPT_TOLERANCE_RAD = np.deg2rad(args.lower_direction_opt_tolerance_deg)
    LOWER_DIRECTION_TASK_WEIGHT = args.lower_direction_task_weight
    FOOT_POSITION_TOLERANCE_M = args.foot_position_tolerance_m
    FOOT_ORIENTATION_TOLERANCE_RAD = np.deg2rad(args.foot_orientation_tolerance_deg)
    TORSO_ORIENTATION_TOLERANCE_RAD = np.deg2rad(args.torso_orientation_tolerance_deg)
    feet_scale = lower_scale if args.feet_scale is None else args.feet_scale
    torso_scale = lower_scale if args.torso_scale is None else args.torso_scale
    root_scale = lower_scale if args.root_scale is None else args.root_scale
    if any(not 0.0 <= x <= 1.0 for x in (feet_scale, torso_scale, root_scale)):
        parser.error('foot, torso, and root scales must be in [0, 1]')
    for name, value in {
        'PHASEMEND_FEET_SCALE': lower_scale if args.feet_scale is None else args.feet_scale,
        'PHASEMEND_TORSO_SCALE': lower_scale if args.torso_scale is None else args.torso_scale,
        'PHASEMEND_ROOT_SCALE': lower_scale if args.root_scale is None else args.root_scale,
        'PHASEMEND_ARM_SCALE_LEFT': args.arm_scale_left,
        'PHASEMEND_ARM_SCALE_RIGHT': args.arm_scale_right,
        'PHASEMEND_ROOT_SLACK_LIMIT_M': args.root_slack_limit_m,
        'PHASEMEND_FOOT_POSITION_TOLERANCE_M': args.foot_position_tolerance_m,
        'PHASEMEND_FOOT_ORIENTATION_TOLERANCE_DEG': args.foot_orientation_tolerance_deg,
        'PHASEMEND_LOWER_DIRECTION_TOLERANCE_DEG': args.lower_direction_tolerance_deg,
        'PHASEMEND_LOWER_DIRECTION_OPT_TOLERANCE_DEG': args.lower_direction_opt_tolerance_deg,
        'PHASEMEND_ARM_DIRECTION_TASK_WEIGHT': args.arm_direction_task_weight,
        'PHASEMEND_WRIST_TASK_WEIGHT': args.wrist_task_weight,
        'PHASEMEND_ARM_POSTURE_TASK_WEIGHT': args.arm_posture_task_weight,
        'PHASEMEND_COLLISION_CLEARANCE_M': args.collision_clearance_m,
        'PHASEMEND_COLLISION_TASK_WEIGHT': args.collision_task_weight,
        'PHASEMEND_IK_MAX_NFEV': args.max_nfev,
    }.items():
        os.environ[name] = str(value)
    OUT.mkdir(parents=True, exist_ok=True)

    with np.load(NPZ, allow_pickle=False) as a:
        data = {k: a[k].copy() for k in a.files}
    names = data['joint_names'].tolist()
    ix = {n: names.index(n) for n in names}
    t = data['t']
    p = data['p_world_m']
    r = data['rot_world']
    with ANCHOR_CONFIG.open(encoding='utf-8') as f:
        exp = json.load(f)
    base_q = np.asarray(exp['reference_anchor_q'], float)
    measured_hand_qpos = np.asarray(exp['measured_nonreference_hand_qpos'], float)
    start_t = args.start_time
    end_t = args.end_time
    playback_slowdown = args.playback_slowdown
    if not 0.0 < start_t < end_t or playback_slowdown < 1.0:
        raise ValueError('Invalid source phase anchor or playback slowdown.')
    i0 = int(np.argmin(np.abs(t - start_t)))
    # Sparse pose checkpoints cover the full squat and return. The later SONIC
    # stream must interpolate these references causally and obey its own guards.
    source_times = np.linspace(start_t, end_t, 33)
    foot_ids = [ix['lfoot'], ix['rfoot']]
    foot_smooth = gaussian_filter1d(p[:, foot_ids], sigma=2, axis=0)
    foot_velocity = np.zeros((len(t), 2), dtype=float)
    dt_source = np.diff(t)
    foot_velocity[1:] = np.linalg.norm(np.diff(foot_smooth, axis=0), axis=2) / dt_source[:, None] / playback_slowdown
    foot_velocity[0] = foot_velocity[1]
    floor_z = np.percentile(foot_smooth[:, :, 2], 5, axis=0)
    raw_contact = ((foot_smooth[:, :, 2] <= floor_z[None, :] + .02)
                   & (foot_velocity <= .015))
    contact_states = binary_opening(
        binary_closing(raw_contact, structure=np.ones((5, 1)), border_value=1),
        structure=np.ones((5, 1)), border_value=0)
    held_foot_pos = foot_smooth.copy()
    held_foot_rot = r[:, foot_ids].copy()
    for side_i in range(2):
        active = False
        held_p = None
        held_r = None
        for k in range(len(t)):
            if contact_states[k, side_i] and not active:
                held_p = foot_smooth[k, side_i].copy()
                held_r = r[k, foot_ids[side_i]].copy()
                active = True
            elif not contact_states[k, side_i]:
                active = False
                held_p = None
                held_r = None
            if active:
                held_foot_pos[k, side_i] = held_p
                held_foot_rot[k, side_i] = held_r
    h0 = (*human_bones(p[i0], r[i0], ix, ix['root'], ix['thorax']),
          held_foot_pos[i0].copy(), held_foot_rot[i0].copy())
    frames = []
    for ts in source_times:
        i = int(np.argmin(np.abs(t - ts)))
        features = human_bones(p[i], r[i], ix, ix['root'], ix['thorax'])
        contacts = contact_states[i].tolist()
        frames.append({'source_t': float(t[i]), 'source_index': i, 'features': features,
                       'root_pos': p[i, ix['root']].copy(),
                       'root_rot': Rotation.from_matrix(r[i, ix['root']]),
                       'root_pos0': p[i0, ix['root']].copy(),
                       'root_rot0': Rotation.from_matrix(r[i0, ix['root']]),
                       'foot_pos': held_foot_pos[i].copy(),
                       'foot_rot': [Rotation.from_matrix(x) for x in held_foot_rot[i]],
                       'foot_rot0': [Rotation.from_matrix(x) for x in h0[5]],
                       'foot_contacts': contacts})

    # Coarse amplitude scan at the deepest source pose. The amplitude maps source
    # pose changes, while morphology separately scales human root displacement.
    deepest = max(frames, key=lambda f: float(f['root_pos0'][2] - f['root_pos'][2]))
    scan = []
    accepted_arm_scale = -1.0
    adapter = ParameterAdapter()
    adapter.data.qpos[2] = .8
    adapter.data.qpos[adapter.addresses] = base_q
    adapter.data.qpos[np.setdiff1d(np.arange(7, adapter.model.nq), adapter.addresses)] = measured_hand_qpos
    mujoco.mj_forward(adapter.model, adapter.data)
    robot_leg_lengths, human_leg_lengths = [], []
    pelvis_body = adapter.model.body('pelvis').id
    for side, prefix in [('left', 'l'), ('right', 'r')]:
        robot_ids = [adapter.model.body(n).id for n in
                     ('%s_hip_pitch_link' % side, '%s_knee_link' % side,
                      '%s_ankle_pitch_link' % side, '%s_ankle_roll_link' % side)]
        robot_points = [adapter.data.xpos[pelvis_body]] + [adapter.data.xpos[x] for x in robot_ids]
        robot_leg_lengths.append(float(sum(np.linalg.norm(b - a) for a, b in zip(robot_points, robot_points[1:]))))
        human_points = [p[i0, ix['root']], p[i0, ix[prefix + 'hipjoint']],
                        p[i0, ix[prefix + 'femur']], p[i0, ix[prefix + 'tibia']],
                        p[i0, ix[prefix + 'foot']]]
        human_leg_lengths.append(float(sum(np.linalg.norm(b - a) for a, b in zip(human_points, human_points[1:]))))
    morphology = float(np.mean(np.asarray(robot_leg_lengths) / np.asarray(human_leg_lengths)))
    robot_arm_lengths, human_arm_lengths = [], []
    for side, prefix in [('left', 'l'), ('right', 'r')]:
        robot_ids = [adapter.model.body(side + suffix).id
                     for suffix in ('_shoulder_pitch_link', '_elbow_link', '_wrist_roll_link')]
        robot_points = [adapter.data.xpos[x] for x in robot_ids]
        robot_arm_lengths.append(float(sum(np.linalg.norm(b - a) for a, b in zip(robot_points, robot_points[1:]))))
        human_points = [p[i0, ix[prefix + name]] for name in ('clavicle', 'humerus', 'radius')]
        human_arm_lengths.append(float(sum(np.linalg.norm(b - a) for a, b in zip(human_points, human_points[1:]))))
    arm_morphology = float(np.mean(np.asarray(robot_arm_lengths) / np.asarray(human_arm_lengths)))
    fit = WholeBodyFit(base_q, h0, measured_hand_qpos, morphology=morphology, arm_morphology=arm_morphology)
    for arm_scale in arm_grid:
        part_scales = {'lower': lower_scale, 'arms': arm_scale, 'torso': torso_scale,
                       'root': root_scale, 'feet': feet_scale}
        target = fit.targets(deepest, part_scales)
        _, row = fit.fit_frame(target, base_q, previous=base_q,
                               max_nfev=args.max_nfev)
        row.pop('q', None)
        row.update({'arm_motion_scale': arm_scale, 'lower_body_motion_scale': lower_scale,
                    'source_t': deepest['source_t'],
                    'pelvis_drop_source_m': float(deepest['root_pos0'][2] - deepest['root_pos'][2])})
        scan.append(row)
        if row['feasible'] and arm_scale > accepted_arm_scale:
            accepted_arm_scale = arm_scale

    # Fit a low-risk trajectory at the largest arm amplitude that passes the deepest-pose scan.
    # Lower body, root, torso and feet retain the already verified low gain.
    chosen_arm_scale = max(accepted_arm_scale, 0.0)
    chosen_arm_scale_left = float(os.environ.get('PHASEMEND_ARM_SCALE_LEFT', chosen_arm_scale))
    chosen_arm_scale_right = float(os.environ.get('PHASEMEND_ARM_SCALE_RIGHT', chosen_arm_scale))
    if not 0.0 <= chosen_arm_scale_left <= 1.0 or not 0.0 <= chosen_arm_scale_right <= 1.0:
        raise ValueError('left/right arm scales must be within [0, 1]')
    chosen_part_scales = {'lower': lower_scale, 'arms': chosen_arm_scale,
                          'arms_left': chosen_arm_scale_left, 'arms_right': chosen_arm_scale_right,
                          'torso': torso_scale, 'root': root_scale, 'feet': feet_scale}
    seed_q = None
    seed_times = None
    seed_path = os.environ.get('PHASEMEND_SEED_CANDIDATE_NPZ')
    if seed_path:
        with np.load(seed_path, allow_pickle=False) as seed_data:
            seed_q = seed_data['q'].copy()
            seed_times = seed_data['source_t'].copy()
    qprev = base_q.copy()
    rootprev = np.zeros(3)
    trajectory = []
    for frame in frames:
        target = fit.targets(frame, chosen_part_scales)
        start_q = qprev
        if seed_q is not None:
            seed_i = int(np.argmin(np.abs(seed_times - frame['source_t'])))
            start_q = seed_q[seed_i]
        qprev, row = fit.fit_frame(target, start_q, previous=qprev, root_previous=rootprev,
                                   max_nfev=args.max_nfev)
        rootprev = np.asarray(row['root_correction_xyz_m'], float)
        row.update({'source_t': frame['source_t'], 'source_index': frame['source_index'],
                    'lower_body_motion_scale': lower_scale, 'arm_motion_scale': chosen_arm_scale,
                    'arm_motion_scale_left': chosen_arm_scale_left,
                    'arm_motion_scale_right': chosen_arm_scale_right,
                    'part_motion_scales': chosen_part_scales,
                    'human_pelvis_delta_xyz_m': (frame['root_pos'] - frame['root_pos0']).tolist(),
                    'human_foot_contact': frame['foot_contacts']})
        trajectory.append(row)

    qarr = np.asarray([np.asarray(row['q'], float) for row in trajectory])
    rootarr = np.asarray([np.asarray(row['root_target_xyz_m'], float) for row in trajectory])
    qvel = np.gradient(qarr, np.asarray([row['source_t'] for row in trajectory]) * playback_slowdown, axis=0)
    summary = {
        'status': 'offline_kinematic_preflight_complete',
        'claim_limit': 'not a SONIC execution or dynamic stability result; foot targets use detected stance anchors and scaled swing trajectories',
        'retarget_acceptance': {'lower_segment_error_deg_max': float(np.rad2deg(LOWER_DIRECTION_TOLERANCE_RAD)), 'upper_segment_error_deg_max': 7.0,
                                'wrist_position_error_m_max': 0.025, 'foot_position_error_m_max': FOOT_POSITION_TOLERANCE_M,
                                'foot_orientation_error_deg_max': float(np.rad2deg(FOOT_ORIENTATION_TOLERANCE_RAD)), 'self_collision_allowed': False,
                                'joint_limits_required': True},
        'mujoco_version': mujoco.__version__, 'source_npz': NPZ.name,
        'wrist_task_weight_per_meter': WRIST_TASK_WEIGHT,
        'arm_direction_task_weight': ARM_DIRECTION_TASK_WEIGHT,
        'arm_posture_task_weight': ARM_POSTURE_TASK_WEIGHT,
        'lower_direction_tolerance_deg': float(np.rad2deg(LOWER_DIRECTION_TOLERANCE_RAD)),
        'lower_direction_optimization_target_deg': float(np.rad2deg(LOWER_DIRECTION_OPT_TOLERANCE_RAD)),
        'foot_position_tolerance_m': FOOT_POSITION_TOLERANCE_M,
        'foot_orientation_tolerance_deg': float(np.rad2deg(FOOT_ORIENTATION_TOLERANCE_RAD)),
        'torso_orientation_tolerance_deg': float(np.rad2deg(TORSO_ORIENTATION_TOLERANCE_RAD)),
        'collision_task_weight': fit.collision_task_weight,
        'collision_clearance_m': fit.collision_clearance_m,
        'morphology_scale_robot_to_human_leg_length': morphology,
        'morphology_scale_robot_to_human_arm_length': arm_morphology,
        'robot_arm_lengths_m': robot_arm_lengths, 'human_arm_lengths_m': human_arm_lengths,
        'robot_leg_lengths_m': robot_leg_lengths, 'human_leg_lengths_m': human_leg_lengths,
        'source_times_s': [float(x) for x in source_times],
        'source_playback_slowdown': playback_slowdown,
        'source_pelvis_drop_max_m': float(np.max(p[:, ix['root'], 2]) - np.min(p[:, ix['root'], 2])),
        'deepest_checkpoint_t_s': deepest['source_t'],
        'deepest_source_pelvis_drop_m': float(deepest['root_pos0'][2] - deepest['root_pos'][2]),
        'requested_lower_body_motion_scale': lower_scale,
        'requested_feet_motion_scale': feet_scale,
        'requested_torso_motion_scale': torso_scale,
        'requested_root_motion_scale': root_scale,
        'chosen_arm_motion_scale_left': chosen_arm_scale_left,
        'chosen_arm_motion_scale_right': chosen_arm_scale_right,
        'scan': scan, 'chosen_part_motion_scales': chosen_part_scales,
        'foot_contact_rule': 'Gaussian-smoothed foot path; per-foot height <= 5th percentile + 2 cm and playback speed <= 0.015 m/s; close gaps shorter than 5 frames and discard contact intervals shorter than 5 frames; stance holds landed target, swing follows scaled source trajectory',
        'foot_contact_fraction_left_right': np.mean(contact_states[(t >= start_t) & (t <= end_t)], axis=0).tolist(),
        'double_support_fraction': float(np.mean(np.all(contact_states[(t >= start_t) & (t <= end_t)], axis=1))),
        'trajectory_feasible_fraction': float(np.mean([row['feasible'] for row in trajectory])),
        'trajectory_max_leg_segment_error_deg': float(max(row['max_leg_segment_error_deg'] for row in trajectory)),
        'trajectory_max_arm_segment_error_deg': float(max(row['max_arm_segment_error_deg'] for row in trajectory)),
        'trajectory_max_foot_position_error_m': float(max(max(row['foot_position_error_m']) for row in trajectory)),
        'trajectory_max_foot_orientation_error_deg': float(max(max(row['foot_orientation_error_deg']) for row in trajectory)),
        'trajectory_max_self_collision_count': int(max(len(row['self_collision_penetrations']) for row in trajectory)),
        'root_slack_limit_m': float(os.environ.get('PHASEMEND_ROOT_SLACK_LIMIT_M', '0.02')),
        'trajectory_max_root_correction_m': float(max(row['root_correction_norm_m'] for row in trajectory)),
        'trajectory_max_joint_velocity_rad_s': float(np.max(np.abs(qvel))),
        'trajectory_max_root_velocity_m_s': float(np.max(np.abs(np.gradient(
            np.asarray([row['root_target_xyz_m'] for row in trajectory]),
            np.asarray([row['source_t'] for row in trajectory]) * playback_slowdown, axis=0)))),
        'rows': trajectory,
    }
    (OUT / 'preflight.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    np.savez_compressed(OUT / 'joint_reference_candidate.npz', source_t=source_times,
                        q=qarr, root_pos=rootarr, motion_scale=np.asarray(lower_scale),
                        lower_body_motion_scale=np.asarray(lower_scale),
                        foot_motion_scale=np.asarray(feet_scale),
                        upper_arm_motion_scale=np.asarray(chosen_arm_scale),
                        upper_arm_motion_scale_left=np.asarray(chosen_arm_scale_left),
                        upper_arm_motion_scale_right=np.asarray(chosen_arm_scale_right),
                        reference_anchor_q=base_q)
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()







