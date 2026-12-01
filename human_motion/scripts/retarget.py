"""MediaPipe world landmarks -> torso-local arm directions -> exact G1 FK fit.

This is a four-joint operator input, NOT a full-body motion retargeter or SMPL.
All angles are radians, in the explicitly named MuJoCo joint order.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'takeover/vendor/sonic'
SCENE = VENDOR / 'gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml'
def arm_names(side='left'):
    if side not in ('left','right'):raise ValueError('Unknown arm side')
    return [f'{side}_{j}_joint' for j in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow')]


ARM_NAMES = arm_names()
NAMES = [f'{s}_{j}_joint' for s in ('left', 'right') for j in
         ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
NAMES += ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
NAMES += [f'{s}_{j}_joint' for s in ('left', 'right') for j in
          ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
           'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
REQUIRED = [11, 12, 13, 15, 23, 24]
REQUIRED_BY_SIDE={'left':REQUIRED,'right':[11,12,14,16,23,24]}
ARM_INDICES={'left':np.arange(15,19),'right':np.arange(22,26)}


def arm_limits(side='left'):
    """Read the same named joints without loading mesh assets for playback."""
    tree=ET.parse(SCENE.parent/'g1_29dof_with_hand.xml')
    ranges={j.attrib['name']:np.fromstring(j.attrib['range'],sep=' ')
            for j in tree.findall('.//joint') if 'name' in j.attrib and 'range' in j.attrib}
    bounds=np.array([ranges[name] for name in arm_names(side)])
    return bounds[:,0].copy(),bounds[:,1].copy()


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-6:
        raise ValueError('Degenerate or missing body direction')
    return v / n


def arm_directions(world,side='left'):
    """Remove camera translation, rotation and body size; no camera-axis guess.

    Body axes: x forward, y anatomical left, z up. Depth is estimated by the
    monocular model; it is not a measured/calibrated 3-D trajectory.
    """
    p = np.asarray(world, float)
    if side not in REQUIRED_BY_SIDE:raise ValueError('Unknown arm side')
    if p.shape != (33, 3) or not np.isfinite(p[REQUIRED_BY_SIDE[side]]).all():
        raise ValueError('Expected finite MediaPipe world landmarks')
    y = unit(p[11] - p[12])
    up = (p[11] + p[12] - p[23] - p[24]) / 2
    z = unit(up - y * np.dot(up, y))
    frame = np.column_stack((unit(np.cross(y, z)), y, z))
    shoulder,elbow,wrist=(11,13,15) if side=='left' else (12,14,16)
    return np.concatenate((frame.T @ unit(p[elbow] - p[shoulder]),
                           frame.T @ unit(p[wrist] - p[elbow])))


class G1Arm:
    def __init__(self,side='left',model=None):
        self.side=side
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.jids = [self.model.joint(n).id for n in arm_names(side)]
        self.addresses = self.model.jnt_qposadr[self.jids]
        self.lower, self.upper = self.model.jnt_range[self.jids].T
        self.bids = [self.model.body(n).id for n in
                     ('torso_link', f'{side}_shoulder_pitch_link',
                      f'{side}_elbow_link', f'{side}_wrist_roll_link')]

    def directions(self, angles):
        self.data.qpos[self.addresses] = angles
        mujoco.mj_forward(self.model, self.data)
        torso, shoulder, elbow, wrist = self.bids
        rotation = self.data.xmat[torso].reshape(3, 3)
        return np.concatenate((rotation.T @ unit(self.data.xpos[elbow]-self.data.xpos[shoulder]),
                               rotation.T @ unit(self.data.xpos[wrist]-self.data.xpos[elbow])))

    def fit(self, target, previous):
        previous = np.clip(previous, self.lower+1e-6, self.upper-1e-6)
        def residual(q):
            return np.r_[self.directions(q)-target, .003*(q-previous)]
        result = least_squares(residual, previous, bounds=(self.lower, self.upper),
                               max_nfev=40, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        actual = self.directions(result.x).reshape(2, 3)
        error = np.degrees(np.arccos(np.clip(np.sum(actual*target.reshape(2, 3), axis=1), -1, 1)))
        return result.x, error


def source_index(times, timestamp):
    """Causal resampling: no future source frame can reach the robot."""
    return int(np.clip(np.searchsorted(times, timestamp, side='right')-1, 0, len(times)-1))


def gap_action(valid, active, gap_seconds, threshold=.3):
    if valid:
        return 'operator' if active else 'takeover'
    return 'release' if active and gap_seconds >= threshold else 'hold'

