"""Frozen-reference takeover; four explicit baselines, no controller retraining."""
import numpy as np
from .motion import vector, GROUPS

METHODS = ('absolute', 'incremental', 'smooth', 'bounded')


def smoothstep(s):
    s = np.clip(s, 0., 1.)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


class Editor:
    def __init__(self, lower, upper, method='bounded', blend=.4, max_speed=1.5, max_accel=8.):
        if method not in METHODS:
            raise ValueError(f'Unknown method {method}')
        if min(blend, max_speed, max_accel) <= 0:
            raise ValueError('Transition duration, speed and acceleration must be positive')
        self.lower, self.upper = vector(lower), vector(upper)
        if np.any(self.lower>=self.upper):
            raise ValueError('Joint lower limits must be smaller than upper limits')
        self.method, self.blend = method, float(blend)
        self.max_speed, self.max_accel = float(max_speed), float(max_accel)
        self.state = 'automatic'
        self.mask = np.zeros(29, dtype=bool)
        self.previous = self.velocity = None
        self.time = 0.
        self.active_since = 0.
        self.release_offset = np.zeros(29)
        self.release_velocity = np.zeros(29)
        self.release_duration=self.blend
        self.anchor = self.operator_anchor = None
        self.target_mode = None
        self.clipped = self.rate_limited = 0

    def takeover(self, reference, operator, group='left_arm', target_mode=None):
        if group not in GROUPS:
            raise ValueError('Unknown joint group')
        if self.state != 'automatic':
            raise ValueError('Release the current intervention before taking over again')
        if target_mode not in (None,'absolute','relative'):
            raise ValueError('Unknown reference target mode')
        self.mask[:] = False
        self.mask[GROUPS[group]] = True
        # Anchor the reference, NOT the measured state or the person's absolute pose.
        self.anchor, self.operator_anchor = vector(reference), vector(operator)
        self.target_mode=target_mode or ('absolute' if self.method=='absolute' else 'relative')
        self.time = 0.
        self.state = 'active'

    def release(self, base, base_velocity):
        if self.state != 'active':
            return
        self.release_offset = self.previous - vector(base)
        self.release_velocity = self.velocity - vector(base_velocity)
        self.release_duration=self.blend
        if self.method=='bounded':
            distance=float(np.max(np.abs(self.release_offset[self.mask])))
            self.release_duration=max(self.blend,1.875*distance/self.max_speed,
                                      float(np.sqrt(5.8*distance/self.max_accel)))
        self.state = 'releasing'
        self.time = 0.

    def step(self, base, base_velocity, operator, dt=.02):
        if not (0 < dt <= .1):
            raise ValueError('Invalid control timestep')
        b, bv, h = vector(base), vector(base_velocity), vector(operator)
        if self.previous is None:
            self.previous, self.velocity = b.copy(), bv.copy()
        desired = b.copy()
        m = self.mask
        if self.state == 'active':
            raw = h if self.target_mode == 'absolute' else self.anchor + h - self.operator_anchor
            alpha = 1. if self.method in ('absolute', 'incremental') else smoothstep(self.time / self.blend)
            desired[m] = b[m] + alpha * (raw[m] - b[m])
        elif self.state == 'releasing':
            # Quintic offset with matched initial offset velocity and zero final derivatives.
            s = np.clip(self.time / self.release_duration, 0., 1.)
            h0 = 1 - smoothstep(s)
            h1 = s - 6*s**3 + 8*s**4 - 3*s**5
            desired[m] += (self.release_offset * h0 + self.release_duration * self.release_velocity * h1)[m]
        if self.state != 'automatic':
            limited = np.clip(desired[m], self.lower[m], self.upper[m])
            self.clipped += int(np.count_nonzero(np.abs(desired[m] - limited) > 1e-9))
            desired[m] = limited
        out = desired.copy()
        if self.method == 'bounded' and self.state == 'active':
            # Acceleration-limited tracking, with braking distance near a held target.
            error = desired[m] - self.previous[m]
            speed = np.minimum(self.max_speed, np.sqrt(2*self.max_accel*np.abs(error)))
            wanted = np.clip(error/dt, -speed, speed)
            vel = np.clip(wanted, self.velocity[m] - self.max_accel*dt,
                          self.velocity[m] + self.max_accel*dt)
            out[m] = np.clip(self.previous[m] + vel*dt, self.lower[m], self.upper[m])
            self.rate_limited += int(np.count_nonzero(np.abs(out[m] - desired[m]) > 1e-6))
        velocity = (out - self.previous) / dt
        # First automatic tick uses the source velocity, subsequent ticks use actual differences.
        self.previous, self.velocity = out.copy(), velocity.copy()
        self.time += dt
        if self.state == 'releasing' and self.time >= self.release_duration:
            # Rejoin the moving baseline by a bounded-time pose/velocity offset fade.
            # Clipping total velocity here can otherwise chase a fast periodic baseline forever.
            self.state = 'automatic'
        return out, velocity
