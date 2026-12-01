"""Explicit conversion between wire (IsaacLab) and UI/physics (MuJoCo) order."""
from pathlib import Path
import numpy as np
import yaml
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

ISAAC_TO_MJ = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
                        11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28])
MJ_TO_ISAAC = np.argsort(ISAAC_TO_MJ)
NAMES = [f'{side}_{joint}_joint' for side in ('left', 'right')
         for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
NAMES += ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
NAMES += [f'{side}_{joint}_joint' for side in ('left', 'right')
          for joint in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                        'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
GROUPS = {'left_arm': list(range(15, 22)), 'right_arm': list(range(22, 29)),
          'arms': list(range(15, 29)), 'waist': list(range(12, 15)),
          'upper_body': list(range(12, 29)), 'full_body': list(range(29))}


def vector(value):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (29,) or not np.isfinite(a).all():
        raise ValueError('Expected 29 finite joint angles in radians, MuJoCo order.')
    return a.copy()


class Motion:
    dt = .02

    def __init__(self, directory, loop=False):
        directory = Path(directory)
        def read(name, columns):
            p = directory / (name + '.csv')
            a = np.loadtxt(p, delimiter=',', skiprows=1, ndmin=2)
            if a.shape[1] != columns or not np.isfinite(a).all():
                raise ValueError(f'Invalid {p}')
            return a
        with (directory / 'joint_pos.csv').open() as file:
            header = file.readline().strip().split(',')
        if header != [f'joint_{i}' for i in range(29)]:
            raise ValueError('Unknown reference joint ordering')
        self.q = read('joint_pos', 29)[:, ISAAC_TO_MJ]
        self.dq = read('joint_vel', 29)[:, ISAAC_TO_MJ]
        self.quat = read('body_quat', 56).reshape(-1, 14, 4)[:, 0]
        if not (len(self.q) == len(self.dq) == len(self.quat)):
            raise ValueError('Reference frame counts differ')
        if np.max(np.abs(np.linalg.norm(self.quat, axis=1) - 1)) > .001:
            raise ValueError('Reference pelvis quaternion must be unit wxyz')
        self.loop=bool(loop)
        self.loop_start=self.loop_end=None
        if self.loop:
            self._build_cycle()

    @staticmethod
    def _close_curve(position,velocity,dt):
        """Match both pose and velocity at a gait seam; preserve the entry boundary."""
        n=len(position)-1
        duration=n*dt
        s=np.linspace(0.,1.,n+1)[:,None]
        delta=position[0]-position[-1]
        delta_v=velocity[0]-velocity[-1]
        corrected=position+(3*s**2-2*s**3)*delta+(s**3-s**2)*duration*delta_v
        corrected_v=velocity+(6*s-6*s**2)*delta/duration+(3*s**2-2*s)*delta_v
        corrected[-1]=corrected[0]
        corrected_v[-1]=corrected_v[0]
        return CubicHermiteSpline(np.arange(n+1)*dt,corrected,corrected_v)

    def _build_cycle(self):
        # This short bundled clip contains acceleration, steady gait, and a stop.
        # Search the steady portion for one same-leg phase recurrence, not the clip ends.
        if len(self.q)<300:
            raise ValueError('Continuous gait needs a reference with a steady walking section')
        scale=np.maximum(self.q[80:360,:12].std(axis=0),.08)
        candidates=[]
        for start in range(85,min(260,len(self.q)-90)):
            for period in range(35,91):
                end=start+period
                if end>=min(360,len(self.q)):
                    continue
                pose_error=np.mean(((self.q[start,:12]-self.q[end,:12])/scale)**2)
                velocity_error=np.mean(((self.dq[start,:12]-self.dq[end,:12])/(6*scale))**2)
                candidates.append((pose_error+.3*velocity_error,start,end))
        _,self.loop_start,self.loop_end=min(candidates)
        start,end=self.loop_start,self.loop_end
        self.period_frames=end-start
        self.period_s=self.period_frames*self.dt
        self.cycle_q=self._close_curve(self.q[start:end+1],self.dq[start:end+1],self.dt)
        angles=np.unwrap(Rotation.from_quat(self.quat[:,[1,2,3,0]]).as_euler('xyz'),axis=0)
        # Local Euler chart is well conditioned for this upright G1 walking reference.
        if np.max(np.abs(angles[start:end+1,1]))>1.:
            raise ValueError('Gait orientation leaves the upright local rotation chart')
        rates=np.gradient(angles,self.dt,axis=0)
        self.cycle_orientation=self._close_curve(angles[start:end+1],rates[start:end+1],self.dt)

    def cycle_index(self,frame):
        if not self.loop or frame<self.loop_start:
            return 0
        return 1+int((frame-self.loop_start)//self.period_frames)

    def describe(self):
        return dict(loop=self.loop,loop_start=self.loop_start,loop_end=self.loop_end,
                    period_s=self.period_s if self.loop else None,
                    source='bundled walking reference; deterministic phase selection and C1 closure')

    def sample(self, frame, moving=True):
        if moving and self.loop and frame>=self.loop_start:
            phase=((float(frame)-self.loop_start)%self.period_frames)*self.dt
            q=self.cycle_q(phase)
            v=self.cycle_q(phase,1)
            quat=Rotation.from_euler('xyz',self.cycle_orientation(phase)).as_quat()[[3,0,1,2]]
            return q.copy(),v.copy(),quat
        # Optional one-shot replay holds endpoints instead of wrapping mismatched clip ends.
        i = int(np.clip(frame, 0, len(self.q) - 1)) if moving else 0
        v = self.dq[i].copy() if moving and 0 <= frame < len(self.q) - 1 else np.zeros(29)
        return self.q[i].copy(), v, self.quat[i].copy()


def limits(vendor):
    p = Path(vendor) / 'gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml'
    c = yaml.safe_load(p.read_text())
    return np.array(c['motor_pos_lower_limit_list']), np.array(c['motor_pos_upper_limit_list'])
