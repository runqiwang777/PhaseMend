"""Simulation-only SONIC walking session with additive whole-body residuals."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = Path(os.environ.get('PHASEMEND_WORKSPACE', str(ROOT / 'workspace')))
sys.path[:0] = [str(ROOT / 'takeover'), str(ROOT / 'human_motion' / 'scripts')]

import takeover.session_staged_standing as sm  # noqa: E402
from takeover.motion import Motion  # noqa: E402
from safe_reference_editor import SafeReferenceEditor  # noqa: E402
from takeover.analyze import analyze  # noqa: E402


class GaitResidualEditor(SafeReferenceEditor):
    """Apply a human joint delta on each moving SONIC gait reference frame."""

    def __init__(self, lower, upper, method='bounded'):
        super().__init__(lower, upper, method=method)
        self.blend = 1.0

    def step(self, base, base_velocity, operator, dt=.02):
        if self.state == 'active' and self.target_mode == 'relative':
            b = np.asarray(base, dtype=float)
            h = np.asarray(operator, dtype=float)
            # The stock relative editor anchors to one frozen reference pose.
            # Here the residual must ride on the current cyclic SONIC reference.
            operator = b + h - self.anchor
        return super().step(base, base_velocity, operator, dt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('session', choices=['session'])
    parser.add_argument('--case', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--port', type=int, default=8792)
    args = parser.parse_args()
    case = json.loads(Path(args.case).read_text(encoding='utf-8'))
    gait_speed_scale = float(case.get('gait_speed_scale', 1.0))
    if not 0.05 <= gait_speed_scale <= 1.0:
        raise ValueError('gait_speed_scale must be in [0.05, 1.0]')

    class TimeScaledMotion(Motion):
        def sample(self, frame, moving=True):
            if moving:
                q, dq, quat = super().sample(float(frame) * gait_speed_scale, moving)
                return q, dq * gait_speed_scale, quat
            return super().sample(frame, moving)

    sm.Motion = TimeScaledMotion
    sm.Editor = GaitResidualEditor
    session_args = argparse.Namespace(
        headless=True, web=True, port=args.port, duration=0.0, scenario='interactive',
        method='bounded', moving=True, once=False, amplitude=0.0, window_frames=51,
        exercise_api=False, exercise_viewer=False, exercise_walking=False,
    )
    session = sm.Session(session_args)
    session.cfg['standing_contact_release'] = True
    session.env['D1_CONTACT_INITIALIZATION'] = '1'
    session.event('wholebody_gait_residual_case', case=case,
                  editor='relative residual added to current cyclic SONIC reference')
    try:
        session.start()
    except KeyboardInterrupt:
        session.phase = 'interrupted'
    except Exception as exc:
        session.error = str(exc)
        session.phase = 'failed'
        print(f'SESSION ERROR {exc}', flush=True)
    finally:
        session.close()
    try:
        metrics = analyze(session.run)
    except Exception as exc:
        metrics = {'analysis_error': str(exc)}
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result = {'run': str(session.run), 'phase': session.phase, 'error': session.error,
              'case': case, 'metrics': metrics}
    (out / 'session_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'run': str(session.run), 'phase': session.phase, 'error': session.error,
                      'metrics': metrics}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
