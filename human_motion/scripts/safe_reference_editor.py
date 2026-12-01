"""Opt-in bounded release for the D3/D4 stationary-reference experiments."""
import numpy as np
from takeover.editor import Editor, smoothstep


class SafeReferenceEditor(Editor):
    def __init__(self,lo,hi,method='bounded'):
        super().__init__(lo,hi,method=method,blend=.2)
        self.last_dt=.02

    def step(self,base,base_velocity,operator,dt=.02):
        self.last_dt=dt
        return super().step(base,base_velocity,operator,dt)

    def release(self,base,base_velocity):
        was_active=self.state=='active'
        super().release(base,base_velocity)
        if not was_active or self.method!='bounded':return
        # The next command is one control step AFTER the current command. At
        # time=0 the old implementation repeats q0 and abruptly forces velocity=0.
        dt=self.last_dt;self.time=dt
        base=np.asarray(base);bv=np.asarray(base_velocity);m=self.mask
        q0=self.previous[m];v0=self.velocity[m]
        for _ in range(50):
            t=np.arange(dt,self.release_duration+dt,dt)
            s=np.clip(t/self.release_duration,0,1)[:,None]
            h0=1-smoothstep(s);h1=s-6*s**3+8*s**4-3*s**5
            path=base[m]+t[:,None]*bv[m]+h0*self.release_offset[m]+self.release_duration*h1*self.release_velocity[m]
            # Match the actual AUTO rejoin, which sends the baseline endpoint.
            path[-1]=base[m]+t[-1]*bv[m]
            v=np.diff(np.vstack([q0,path]),axis=0)/dt
            a=np.diff(np.vstack([v0,v]),axis=0)/dt
            if (np.max(np.abs(v))<=self.max_speed+1e-8 and np.max(np.abs(a))<=self.max_accel+1e-8
                and np.all(path>=self.lower[m]) and np.all(path<=self.upper[m])):
                return
            self.release_duration*=1.2
        raise ValueError('No bounded release profile for current pose/velocity')
