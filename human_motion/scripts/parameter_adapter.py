"""Named G1 joint references -> torso-local wrist positions and bounded static IK.

Position-only D2 adapter; does not claim dynamic stability or wrist orientation.
"""
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.optimize import least_squares
from retarget import SCENE, NAMES, ARM_INDICES


class ParameterAdapter:
    def __init__(self, scene=SCENE):
        self.model=mujoco.MjModel.from_xml_path(str(scene))
        self.data=mujoco.MjData(self.model)
        self.names=list(NAMES)
        ids=np.array([self.model.joint(n).id for n in self.names])
        self.addresses=self.model.jnt_qposadr[ids]
        self.dofs=self.model.jnt_dofadr[ids]
        self.lower,self.upper=self.model.jnt_range[ids].T.copy()
        self.torso=self.model.body('torso_link').id
        self.wrists={s:self.model.body(s+'_wrist_roll_link').id for s in ARM_INDICES}
        self.shoulders={s:self.model.body(s+'_shoulder_pitch_link').id for s in ARM_INDICES}

    def _set(self,q):
        q=np.asarray(q,float)
        if q.shape!=(29,) or not np.isfinite(q).all():raise ValueError('Expected 29 finite radians, MuJoCo named order')
        self.data.qpos[self.addresses]=q
        mujoco.mj_forward(self.model,self.data)

    def forward(self,q):
        self._set(q)
        rt=self.data.xmat[self.torso].reshape(3,3)
        return {s:rt.T@(self.data.xpos[b]-self.data.xpos[self.torso]) for s,b in self.wrists.items()}

    def jacobian(self,q,sides=('left','right'),indices=None):
        self._set(q)
        indices=np.arange(29) if indices is None else np.asarray(indices,int)
        rt=self.data.xmat[self.torso].reshape(3,3)
        jt,jr=np.zeros((3,self.model.nv)),np.zeros((3,self.model.nv))
        mujoco.mj_jacBody(self.model,self.data,jt,jr,self.torso)
        blocks=[]
        for side in sides:
            jw=np.zeros_like(jt);unused=np.zeros_like(jt)
            mujoco.mj_jacBody(self.model,self.data,jw,unused,self.wrists[side])
            x,y,z=self.data.xpos[self.wrists[side]]-self.data.xpos[self.torso]
            skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            blocks.append((rt.T@(jw-jt+skew@jr))[:,self.dofs[indices]])
        return np.vstack(blocks)

    def distance_lower_bound(self,q,targets):
        self._set(q);rt=self.data.xmat[self.torso].reshape(3,3)
        out={}
        for side,target in targets.items():
            reach=0.;b=self.wrists[side]
            while b!=self.shoulders[side]:
                reach+=float(np.linalg.norm(self.model.body_pos[b]));b=int(self.model.body_parentid[b])
            shoulder=rt.T@(self.data.xpos[self.shoulders[side]]-self.data.xpos[self.torso])
            out[side]=max(0.,float(np.linalg.norm(np.asarray(target)-shoulder))-reach)
        return out

    def solve(self,targets,base,seed=None,tolerance_m=.003,max_nfev=100):
        sides=tuple(targets)
        if not sides or any(s not in ARM_INDICES for s in sides):raise ValueError('Unknown target sides')
        target=np.concatenate([np.asarray(targets[s],float) for s in sides])
        if target.shape!=(3*len(sides),) or not np.isfinite(target).all():raise ValueError('Invalid torso-local target in metres')
        base=np.asarray(base,float).copy();self._set(base)
        ids=np.concatenate([ARM_INDICES[s] for s in sides])
        seed=base.copy() if seed is None else np.asarray(seed,float).copy()
        self._set(seed)
        q=base.copy();weight=1e-4
        def residual(x):
            q[ids]=x;actual=self.forward(q)
            return np.r_[np.concatenate([actual[s] for s in sides])-target,weight*(x-base[ids])]
        def jac(x):
            q[ids]=x
            return np.vstack([self.jacobian(q,sides,ids),weight*np.eye(len(ids))])
        start=time.perf_counter()
        fit=least_squares(residual,np.clip(seed[ids],self.lower[ids]+1e-8,self.upper[ids]-1e-8),jac=jac,
            bounds=(self.lower[ids],self.upper[ids]),max_nfev=max_nfev,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        elapsed=1000*(time.perf_counter()-start);q=base.copy();q[ids]=fit.x
        actual=self.forward(q);errors={s:float(np.linalg.norm(actual[s]-targets[s])) for s in sides}
        untouched=np.setdiff1d(np.arange(29),ids)
        j=self.jacobian(q,sides,ids);sv=np.linalg.svd(j,compute_uv=False)
        j0=self.jacobian(base,sides,ids);delta=target-np.concatenate([self.forward(base)[s] for s in sides])
        tangent=delta-j0@np.linalg.pinv(j0,rcond=1e-6)@delta
        bound=self.distance_lower_bound(base,targets)
        return dict(q=q,actual=actual,errors_m=errors,task_satisfied=max(errors.values())<=tolerance_m,
            optimizer_success=bool(fit.success),status=int(fit.status),nfev=int(fit.nfev),compute_ms=elapsed,
            singular_values=sv.tolist(),task_rank=int(np.sum(sv>1e-6)),
            tangent_projection_residual_m=float(np.linalg.norm(tangent)),
            certified_distance_lower_bound_m=bound,
            within_limits=bool(np.all(q>=self.lower-1e-10) and np.all(q<=self.upper+1e-10)),
            unedited_max_change_rad=float(np.max(np.abs(q[untouched]-base[untouched]))))
