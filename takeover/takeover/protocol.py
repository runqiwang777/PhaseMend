"""SONIC packed protocol v1, topic + 1280 byte JSON header + little endian arrays."""
import json
import numpy as np
from .motion import MJ_TO_ISAAC


def pack(q, dq, quat, frame_index, timestamp):
    q, dq, quat = (np.atleast_2d(np.asarray(a)) for a in (q, dq, quat))
    n = len(q)
    if q.shape != (n, 29) or dq.shape != q.shape or quat.shape != (n, 4):
        raise ValueError('Invalid reference window shapes')
    if not all(np.isfinite(a).all() for a in (q, dq, quat)) or not np.isfinite(timestamp):
        raise ValueError('Non-finite streamed reference')
    if np.max(np.abs(np.linalg.norm(quat, axis=1) - 1)) > .001:
        raise ValueError('Quaternion must be unit wxyz')
    fields = [('joint_pos', 'f32', [n, 29]), ('joint_vel', 'f32', [n, 29]),
              ('body_quat', 'f32', [n, 4]), ('frame_index', 'i64', [n]),
              ('timestamp_monotonic', 'f64', [n]), ('catch_up', 'u8', [1])]
    header = json.dumps(dict(v=1, endian='le', count=n,
                           fields=[dict(name=k, dtype=d, shape=s) for k,d,s in fields]),
                        separators=(',', ':')).encode()
    if len(header) > 1280:
        raise ValueError('Oversized protocol header')
    arrays = [q[:, MJ_TO_ISAAC].astype('<f4'), dq[:, MJ_TO_ISAAC].astype('<f4'),
              quat.astype('<f4'), np.arange(frame_index, frame_index+n, dtype='<i8'),
              np.full(n, timestamp, dtype='<f8'), np.array([0], dtype='u1')]
    return b'pose' + header.ljust(1280, b'\0') + b''.join(a.tobytes(order='C') for a in arrays)
