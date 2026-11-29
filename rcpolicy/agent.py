from __future__ import annotations
import math
import os
import traceback
import numpy as np
from . import geometry as G
from . import gripper as GR
from .motion import IKError, Motion, topdown_R, wrap
from .robot import HOME_Q, TABLE_Z, Robot
_b = '__obs__'
_a = 16

def _d(name: str) -> str:
    import re
    return re.split('[@#]', name)[0]

def _c(plan: dict, s0: int, i_div: int) -> list:
    from .twin import safe_name
    ph = list(plan.get('phases') or [])
    out = []
    for _e, _h in plan.get('goals') or []:
        sn = safe_name(_e)
        _f = [k for k, (_ps, nm) in enumerate(ph) if nm == f'release {sn}']
        if not _f:
            continue
        k = _f[-1]
        if k + 1 >= len(ph) or ph[k + 1][0] - s0 > i_div:
            continue
        if any((nm.startswith(f'retry {sn}') and ps - s0 <= i_div for ps, nm in ph[k + 1:])):
            continue
        out.append((_e, _h))
    return out

class Agent:

    def __init__(self, robot: Robot, perceiver, log=print) -> None:
        self.robot = robot
        self.motion = Motion(robot)
        self.perceiver = perceiver
        self.log = log
        self.gen = None
        self.buf: list = []
        self.waiting = False
        self.finished = False
        self.episode = None
        self.obs = None
        from . import memory as _mem
        self.memory = _mem.TaskMemory(log=log) if _mem.enabled() else None
        self.variant = 0
        from . import fixer as _fx
        self.fixer = _fx.Fixer(log=log) if _fx.enabled() else None
    FLANGE_CAP = float(os.environ.get('RCP_FCAP', '0.52'))

    def act(self, obs: dict) -> list:
        import time as _t
        _i = _t.time()
        out = []
        try:
            ep = obs.get('episode_id')
            if self._pending and self._pending_ep == ep:
                out, self._pending = (self._pending[:_a], self._pending[_a:])
                return out
            self._pending = []
            raw = self._act(obs)
            out = self._speed_limit(raw)
            self._pending_ep = ep
            out, self._pending = (out[:_a], out[_a:])
            return out
        finally:
            dt = _t.time() - _i
            self.act_time += dt
            if self.memory is not None:
                self.memory.note_act(int(obs.get('step', 0)), len(out), dt)
            if self.fixer is not None:
                self.fixer.note_act(int(obs.get('step', 0)), len(out))
    _pending: list = []
    _pending_ep = None
    _real_target = None
    _real_target_ep = None
    _target_at_chunk_start = HOME_Q

    def _speed_limit(self, acts: list) -> list:
        if self._real_target is None or self._real_target_ep != self.episode:
            self._real_target = self._target_at_chunk_start.copy()
            self._real_target_ep = self.episode
        out = []
        t = self._real_target
        for d, g in acts:
            d = np.clip(np.asarray(d, float), -0.05, 0.05)
            v = self.robot.flange_speed(t + d, d)
            n = max(1, int(math.ceil(v / self.FLANGE_CAP)))
            for _ in range(n):
                out.append(([float(x) for x in d / n], g))
            t = t + d
        self._real_target = t
        return out

    def budget_left(self) -> float:
        return float(os.environ.get('RCP_ACT_BUDGET', '50')) - self.act_time

    def _act(self, obs: dict) -> list:
        ep = obs.get('episode_id')
        if self.gen is None or (obs.get('step', 0) == 0 and ep != self.episode) or ep != self.episode:
            self._start(obs)
        self.obs = obs
        if self.waiting:
            self.waiting = False
            self._advance(obs)
        while len(self.buf) < _a and (not self.waiting) and (not self.finished):
            self._advance(None)
        if not self.buf:
            if self.waiting:
                self.waiting = False
                self._advance(obs)
                while len(self.buf) < _a and (not self.waiting) and (not self.finished):
                    self._advance(None)
        if not self.buf:
            self.buf = self.motion.hold(1)
        out, self.buf = (self.buf[:_a], self.buf[_a:])
        return out
    act_time = 0.0
    REAL_FLAGS_DEFAULT = 'RC_THREADGRASP=0+RCP_RETIME=0+RC_PHASE_SEARCH=0+RC_B1_FAST=0+RC_B30_AFTER_TOPPLE=0+RCP_TRAYFAST=0+RCP_FULLRATE=0+RCP_LOOKYAW=0+RCP_FLIP0=0+RCP_SIDECAM=0+RCP_MV2=0+RCP_GOALSIDE=0+RCP_R2C=0+RCP_RETARGET=0+RCP_NUTSIZE_RELAX=0+RCP_NUTTRAY_TOL=0+RCP_TRAYSPREAD_NUT=0+RCP_PRESS_FAST=0+RCP_NO_PUSHOVER=0+RCP_VIEW_MOD=0+RCP_LC_SKIPBOLT=0+RCP_CARRY_BLEND=0+RCP_ZCAP=0+RCP_REALFIX=1+RCP_PICK_BLEND=0+RCP_PICK_CLOSE=0+RCP_PICK_SETTLE=0+RCP_PICK_PRECLOSE=0+RCP_NUT_SKEW=0+RCP_SPEEDSEARCH=0+RCP_LAGTOL=2+RCP_REALGRIP=1+RCP_REALCLOSE=12+RCP_REALOPEN=8+RCP_REALLOOK=3+RCP_TRAYDROP=0.02+RCP_REALNUT30=1+RCP_REALCONTRAST=15'
    TASK_FLAGS_DEFAULT = '3:RCP_MEMORY=1+RCP_FIXER_PRE=1+RCP_FULLRATE=1+RCP_CARRY_BLEND=1+RCP_NUT_SKEW=1+RCP_PICK_BLEND=1+RCP_PICK_CLOSE=1+RCP_PICK_VTOUCH=0.15+RCP_RETIME_TOL=0.002;1:RCP_TRAYFAST=0+RC_B30_AFTER_TOPPLE=0+RCP_LOOKYAW=0+RC_B1_FAST=0+RC_PHASE_SEARCH=0;4:RCP_FULLRATE=1;2:RCP_FULLRATE=1+RCP_CARRY_BLEND_HEAVY=1+RCP_CARRY_BLEND=1+RCP_NUT_SKEW=1+RCP_PICK_BLEND=1+RCP_PICK_CLOSE=1+RCP_PICK_VTOUCH=0.15+RCP_RETIME_TOL=0.002;bolt_and_nut_to_fixture:RCP_VIEW_MOD=1+RCP_LC_SKIPBOLT=1+RCP_CARRY_BLEND=1+RCP_NUT_SKEW=1+RCP_PICK_BLEND=1+RCP_PICK_CLOSE=1+RCP_PICK_VTOUCH=0.15'

    def _apply_task_flags(self, task_id) -> None:
        for k, v in getattr(self, '_flag_undo', {}).items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._flag_undo = {}
        spec = os.environ.get('RCP_TASKFLAGS', self.TASK_FLAGS_DEFAULT)
        for entry in filter(None, spec.split(';')):
            _k, _, _j = entry.partition(':')
            if _k.strip() != str(task_id):
                continue
            for kv in filter(None, _j.split('+')):
                k, _, v = kv.partition('=')
                self._flag_undo.setdefault(k, os.environ.get(k))
                os.environ[k] = v
            self.log(f'[agent] task {task_id}: switches {_j}')

    def _start(self, obs: dict) -> None:
        self._apply_task_flags(obs.get('task_id', ''))
        self.episode = obs.get('episode_id')
        self.act_time = 0.0
        self._real_target = None
        self._target_at_chunk_start = HOME_Q.copy()
        from .robot import REAL_GRIPPER_START_MAX
        try:
            _l = float(obs['proprio']['gripper'])
        except Exception:
            _l = 1.0
        real = obs.get('step', 0) == 0 and 0.5 < _l < REAL_GRIPPER_START_MAX
        if not real and obs.get('step', 0) == 0 and (os.environ.get('RCP_REALQ0', '0') == '1'):
            try:
                from .robot import SIM_START_Q, SIM_START_V
                _q0d = float(np.max(np.abs(np.asarray(obs['proprio']['joint_pos'], float) - np.asarray(SIM_START_Q))))
                _v0d = float(np.max(np.abs(np.asarray(obs['proprio'].get('joint_vel', SIM_START_V), float) - np.asarray(SIM_START_V))))
                if _q0d < 0.05 and (_q0d > 3e-06 or _v0d > 0.0002):
                    real = True
                    self.log(f'[agent] real arm (first joint reading {_q0d:.2e} rad, velocity {_v0d:.2e} rad/s off the simulator start)')
            except Exception:
                pass
        if real:
            self._was_real = True
        elif getattr(self, '_was_real', False):
            real = True
            self.log('[agent] real arm kept from an earlier episode of this run')
        self.robot.set_real_camera(real)
        self._real_off = set()
        from . import c2plan as _c2
        _c2.REAL = bool(real)
        if real:
            self.log(f'[agent] real arm (gripper reads {_l:.2f} at step 0): using the real wrist camera')
            for kv in filter(None, os.environ.get('RCP_REALFLAGS', self.REAL_FLAGS_DEFAULT).split('+')):
                k, _, v = kv.partition('=')
                self._flag_undo.setdefault(k, os.environ.get(k))
                os.environ[k] = v
            self._real_off = {kv.partition('=')[0] for kv in os.environ.get('RCP_REALFLAGS', self.REAL_FLAGS_DEFAULT).split('+') if kv}
            self.log(f'[agent] real arm switches {os.environ.get('RCP_REALFLAGS', self.REAL_FLAGS_DEFAULT)}')
        _lagset = os.environ.get('RCP_LAGTOL', '0') if real else '0'
        self._configured_reading_lag = {'1': 1, '2': 2, '3': 3}.get(_lagset, 0)
        from . import memory as _mem
        if self.memory is None and _mem.enabled():
            self.memory = _mem.TaskMemory(log=self.log)
        if self.memory is not None and (not _mem.enabled()):
            self.variant = 0
        elif self.memory is not None:
            self.variant = self.memory.start(obs.get('task_id', ''), self.episode)
        if self.perceiver is not None:
            self.perceiver.variant = self.variant
        if self.fixer is not None:
            self.fixer.start(self, obs.get('task_id', ''), self.episode)
        self.motion.reset()
        self.buf, self.waiting, self.finished = ([], False, False)
        self.gen = self._safe_script(obs)
        self._primed = False

    @property
    def reading_lag(self) -> int:
        return getattr(self, '_configured_reading_lag', 0) if self.robot.real_cam else 0

    def _advance(self, value) -> None:
        try:
            if not self._primed:
                self._primed = True
                item = next(self.gen)
            else:
                item = self.gen.send(value)
        except StopIteration:
            self.finished = True
            return
        if isinstance(item, str) and item == _b:
            self.waiting = True
        elif item:
            self.buf.extend(item)

    def _safe_script(self, obs):
        for restart in range(3):
            try:
                yield from self.script(obs)
                break
            except Exception as exc:
                self.log(f'[agent] script error (restart {restart}): {exc!r}\n{traceback.format_exc()}')
                try:
                    p, _m = self.motion.pose()
                    yield self.motion.hold(4, grip=1.0)
                    yield self.motion.line(p + np.array([0, 0, 0.08]), _m, vmax=0.5, grip=1.0)
                except Exception:
                    pass
                obs = (yield _b)
        while True:
            yield self.motion.hold(_a)

    def wait_obs(self):
        _lk = int(os.environ.get('RCP_REALLOOK', '0') or 0)
        if _lk > 0:
            yield from self.settle(max_steps=16, tol=0.002)
            yield self.motion.hold(_lk)
        obs = (yield _b)
        return obs

    def settle(self, max_steps: int=20, tol: float=0.003):
        for _ in range(max_steps // 2):
            obs = (yield _b)
            q = np.array(obs['proprio']['joint_pos'])
            if np.max(np.abs(q - self.motion.target)) < tol:
                return obs
            yield self.motion.hold(2)
        obs = (yield _b)
        return obs

    def grip_yaw(self, desired: float) -> float:
        _u, _r = self.motion.pose()
        cur = math.atan2(_r[1, 1], _r[0, 1])
        best = desired
        for k in (-2, -1, 0, 1, 2):
            c = desired + k * math.pi
            if abs(wrap(c - cur)) < abs(wrap(best - cur)) or (k == 0 and False):
                best = c
        return cur + wrap(best - cur)

    def _init_world(self, obs):
        if self.fixer is not None:
            self.fixer.pre_survey()
        w = self.perceiver.initial(self, obs)
        if hasattr(w, '__next__'):
            w = (yield from w)
        if self.fixer is not None and w is not None:
            self.fixer.progress(len(w.goals), int((self.obs or {}).get('step', 0)))
        if os.environ.get('RCP_ORACLE') and getattr(self, '_truth_env', None) is not None and (w is not None):
            self._oracle(w, 'survey', log_only=True)
        return w

    def _oracle(self, world, tag, log_only=False):
        import json as _json
        from rc_engine.cell import BASE_Z
        _eb = self._truth_env
        modes = set(os.environ.get('RCP_ORACLE', '').split('+'))
        step = int((self.obs or {}).get('step', 0))
        _5 = _eb.fixture_pose
        _6 = (float(_5.x), float(_5.y), float(_5.yaw))
        _4 = tuple((float(v) for v in world.fixture))
        _8 = {'tag': tag, 'step': step, 'fix_dxy_mm': [round((_4[0] - _6[0]) * 1000.0, 2), round((_4[1] - _6[1]) * 1000.0, 2)], 'fix_dyaw_deg': round(math.degrees((_4[2] - _6[2] + math.pi) % (2 * math.pi) - math.pi), 3), 'seats': {}, 'parts': []}
        _ab, _cb = (G.seats(_4), G.seats(_6))
        for _w, seat in world.goals:
            _bb = seat.split('+')[0]
            if _bb in _ab:
                _8['seats'][_bb] = np.round((_ab[_bb].xy - _cb[_bb].xy) * 1000.0, 2).tolist()
        truth = []
        for name, tp in _eb._parts.items():
            pos, rot = _eb.part_pose(name)
            if pos[2] < -0.1:
                continue
            truth.append((name, tp.part.part_id, np.asarray(pos, float) - np.array([0, 0, BASE_Z]), np.asarray(rot, float)))
        _7 = {n for n, _s in world.goals}
        for n, p in world.parts.items():
            if p.part_id not in G.KIT:
                continue
            _1 = [t for t in truth if G.KIT.get(t[1], {}).get('shape') == p.shape]
            if not _1:
                continue
            t = min(_1, key=lambda t_: np.linalg.norm(t_[2][:2] - p.pos[:2]) + (0.0 if t_[1] == p.part_id else 0.01))
            d = (np.asarray(p.pos, float) - t[2]) * 1000.0
            if np.linalg.norm(d[:2]) > 40:
                continue
            _y = 0 if p.shape == 'bolt' else 2
            _0 = float(np.clip(np.dot(np.asarray(p.rot, float)[:, _y], t[3][:, _y]), -1, 1))
            if p.shape != 'bolt':
                _0 = abs(_0)
            _gb = math.atan2(p.rot[1][0], p.rot[0][0])
            _hb = math.atan2(t[3][1][0], t[3][0][0])
            per = 360.0 if p.shape == 'bolt' else 60.0
            _2 = (math.degrees(_gb - _hb) + per / 2) % per - per / 2
            _fb = float(t[3][2, 0])
            _db = ('standing' if _fb < -0.95 else 'lying' if abs(_fb) < 0.15 else 'leaning') if p.shape == 'bolt' else 'flat' if abs(t[3][2, 2]) > 0.9 else 'edge'
            _8['parts'].append({'n': n, 'pid': p.part_id, 'tpid': t[1], 'goal': n in _7, 'd_mm': np.round(d, 2).tolist(), 'axis_deg': round(math.degrees(math.acos(_0)), 2), 'yaw_deg': round(_2, 2), 'pose': p.extra.get('pose') or ('edge' if p.extra.get('on_edge') else None), 'tpose': _db, 'unseen': bool(p.extra.get('unseen')), 'fix': bool(p.extra.get('on_fixture'))})
            _8['parts'][-1].update(tilt=[round(math.degrees(math.asin(float(np.clip(p.rot[2][_y], -1, 1)))), 2), round(math.degrees(math.asin(float(np.clip(t[3][2][_y], -1, 1)))), 2)])
            same = _8['parts'][-1]['pose'] in (_db, None) or ((_8['parts'][-1]['pose'] == 'edge') == (_db == 'edge') and p.shape != 'bolt')
            if not log_only and t[1] == p.part_id and (not p.extra.get('on_fixture')) and same and ('snap' in modes or 'xyyaw' in modes):
                _3 = math.radians(_2)
                if p.shape == 'bolt' and _db == 'standing' or p.shape == 'washer':
                    _3 = 0.0
                elif p.shape == 'nut' and _db == 'edge':
                    _3 = (math.atan2(p.rot[1][2], p.rot[0][2]) - math.atan2(t[3][1][2], t[3][0][2]) + math.pi / 2) % math.pi - math.pi / 2
                _z, _9 = (math.cos(_3), math.sin(_3))
                _v = np.array([[_z, -_9, 0], [_9, _z, 0], [0, 0, 1.0]])
                if 'snap' in modes:
                    p.pos = np.array([p.pos[0], p.pos[1], t[2][2]])
                    p.rot = _v @ t[3]
                else:
                    p.pos = np.array([t[2][0], t[2][1], p.pos[2]])
                    p.rot = _v.T @ np.asarray(p.rot, float)
            if not log_only and 'part' in modes and (t[1] == p.part_id) and (not p.extra.get('on_fixture')):
                p.pos, p.rot = (t[2].copy(), t[3].copy())
                if p.shape == 'bolt':
                    p.extra['pose'] = _db
                    p.extra.pop('lean_fit', None)
        if not log_only and 'fix' in modes:
            world.fixture = _6
        print('[oracle] ' + _json.dumps(_8), flush=True)

    def _wash_looks(self, world, lost_):
        from . import views
        bolts = [n for n, p in world.parts.items() if p.part_id.startswith('bolt') and (not p.extra.get('on_fixture'))]
        if bolts:
            b = max(bolts, key=lambda n: G.KIT[world.parts[n].part_id]['L'])
            st = (yield from self.perceiver.refine(self, world.parts[b], force='standing'))
            k = G.KIT[st.part_id]
            _ob = k['L'] + k['hh']
            st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * _ob])
            st = (yield from self.perceiver.refine(self, st, force='standing'))
            st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * _ob])
            yield from self.settle(max_steps=10, tol=0.002)
            st = (yield from self.perceiver.refine(self, st, force='standing'))
            _mb = self.obs or {}
            try:
                _kb, _jb = self.robot.wrist_cam(np.array(_mb['proprio']['joint_pos'], float))
                _lb = float(os.environ.get('RCP_WASH_K', '0.09'))
                _ib, by = (float(v) * 0.001 for v in os.environ.get('RCP_WASH_B0', '0.17:0.69').split(':'))
                if float(np.abs(_jb - views.DOWN_CAM_R).max()) > 0.05:
                    _ib = by = 0.0
                if st.extra.get('lc') is not None:
                    _ib = by = _lb = 0.0
                xy = np.asarray(st.pos[:2], float)
                _pb = (xy - np.array([_ib, by]) - _lb * np.asarray(_kb[:2], float)) / (1.0 - _lb)
                if np.linalg.norm(_pb - xy) < 0.004:
                    self.log(f'[wash] bolt axis {np.round(xy, 4).tolist()} -> {np.round(_pb, 4).tolist()} (camera off by {np.round((_kb[:2] - xy) * 1000, 1).tolist()} mm)')
                    st.pos = np.array([_pb[0], _pb[1], st.pos[2]])
            except Exception as exc:
                self.log(f'[wash] bolt axis correction skipped: {exc!r}')
            st.rot = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
            st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * _ob])
            st.extra['pose'] = 'standing'
            world.parts[b] = st
        for _nb, seat in list(world.goals):
            if _nb in world.parts:
                st = (yield from self.perceiver._refine(self, world.parts[_nb]))
                world.parts[_nb] = st
                if st.extra.get('lost') and os.environ.get('RCP_F2', '1') == '1':
                    lost_.append((_nb, seat))
        self.log('[wash] est ' + ' '.join((f'{p_.part_id.split('_')[0]} {np.round(p_.pos[:2], 5).tolist()}' for p_ in world.parts.values() if p_.part_id in G.TARGET_PARTS)))
    twin = None

    def _reloc_count(self, seat) -> int:
        return getattr(self, '_reloc', {}).get((getattr(self.perceiver, 'goal_episode', None), seat), 0)

    def _relocate_plan(self, world, pr, step):
        import copy
        from .twin import relocate_expert
        if not world.goals or self.budget_left() < 25.0:
            return None
        _sb, seat = world.goals[0]
        part = world.parts.get(_sb)
        if part is None or part.extra.get('unseen'):
            return None
        key = (getattr(self.perceiver, 'goal_episode', None), seat)
        _qb = getattr(self, '_reloc', {})
        self._reloc = _qb
        if _qb.get(key, 0) >= 2:
            return None
        _qb[key] = _qb.get(key, 0) + 1
        w = copy.copy(world)
        w.goals = [(_sb, seat)]
        import time as _t
        from .twin import generic_expert
        _ub = _t.time()
        cap = max(3.0, min(10.0, self.budget_left() - 20.0))
        first, chosen = (None, None)
        for _tb in range(4):
            if _t.time() - _ub > cap:
                break
            env, names = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step)
            if env is None or _sb not in names:
                return None
            state = {}
            full = self.twin.plan(env, relocate_expert(self.twin.ex, self.twin.el, names[_sb], state, rank=_tb, then=generic_expert(self.twin.ex, self.twin.el, checkpoints=False)))
            self.twin.ex._c_checkpoints = True
            self.log(f'[agent] relocate {_sb} (option {_tb}): {state.get('done')}, then goal success {full['success']}, err {str(full['err'])[:80]}')
            if not state.get('done'):
                if 'already' in str(full['err']) or 'no relocation spot' in str(full['err']):
                    break
                continue
            if first is None:
                first = _tb
                _rb = str(state.get('done'))
            if full['success']:
                chosen = _tb
                break
            if state.get('done') in ('laid down', 'toppled'):
                break
        if first is None or (chosen is None and _rb.startswith('moved')):
            return None
        if chosen is not None and _rb.startswith('moved') and (os.environ.get('RCP_RELOC_FULL', '1') == '1'):
            full['goals'] = [(_sb, seat)]
            self.log(f'[agent] relocate {_sb} and do its goal in one plan ({len(full['actions'])} steps)')
            return full
        env, names = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step)
        if env is None or _sb not in names:
            return None
        state = {}
        plan = self.twin.plan(env, relocate_expert(self.twin.ex, self.twin.el, names[_sb], state, rank=first if chosen is None else chosen))
        self.twin.ex._c_checkpoints = True
        self.log(f'[agent] relocate {_sb}: {state.get('done')}, {len(plan['actions'])} steps, err {plan['err']}')
        if not state.get('done') or plan['err'] or (not plan['actions']):
            return None
        plan['checkpoint'] = state['done']
        return plan

    def _inhand_offset(self, obs, c):
        from .perception import CLASS_OFFSET, backproject_plane, part_instances, project
        try:
            img, _2b, _zb, _xb = self.perceiver.look(obs)
            q = np.array(obs['proprio']['joint_pos'])
            _3b = self.perceiver.seg(c['img'])
            _0b, _yb = self.robot.wrist_cam(c['q'])
            K = self.robot.K_wrist
            uv0 = project(K, _0b, _yb, np.asarray(c['pos'], float)[None])[0]

            def blob(lb):
                _qh = [b for b in part_instances(lb) if b['px'] >= 40]
                if not _qh:
                    return None
                b = min(_qh, key=lambda b_: np.linalg.norm(b_['centroid'] - uv0))
                return b if np.linalg.norm(b['centroid'] - uv0) < 60 else None
            _wb, _vb = (blob(_3b), blob(_2b))
            if _wb is None or _vb is None or (not 0.6 < _vb['px'] / max(1, _wb['px']) < 1.6):
                self.log(f'[agent] in-hand look: no match (twin {_wb is not None}, real {_vb is not None})')
                return None
            z = float(c['pos'][2])
            pt = backproject_plane(K, _0b, _yb, np.asarray(_wb['centroid'], float)[None], z)[0]
            pr = backproject_plane(K, _zb, _xb, np.asarray(_vb['centroid'], float)[None], z)[0]
            _6b = self.robot.tcp(c['q'])
            _5b = self.robot.tcp(q)
            dt = _6b[1].T @ (pt - _6b[0])
            _1b = _5b[1].T @ (pr - _5b[0])
            d = _1b - dt
            d[2] = 0.0 if abs(_6b[1][2, 2]) > 0.9 else d[2]
            _4b = float(np.linalg.norm(d))
            te = getattr(self, '_truth_env', None)
            if te is not None:
                base_z = 0.187
                cands = [n for n in te.part_body if te._parts[n].part.part_id == c['part'].split('_last')[0].split('_2')[0] or c['part'].startswith(te._parts[n].part.part_id.replace('@', '_'))]
                if cands:
                    tp = min((te.part_pose(n)[0] - np.array([0, 0, base_z]) for n in cands), key=lambda v: np.linalg.norm(v - pr))
                    _7b = _5b[1].T @ (tp - _5b[0]) - _6b[1].T @ (np.asarray(c['pos']) - _6b[0])
                    self.log(f'[agent] in-hand TRUE offset {np.round(_7b * 1000, 1).tolist()} mm')
            self.log(f'[agent] in-hand look {c['part']}: offset {np.round(d * 1000, 1).tolist()} mm')
            if 0.0007 < _4b < 0.015:
                return d
        except Exception as exc:
            self.log(f'[agent] in-hand look failed: {exc!r}'[:200])
        return None

    def _shift_rest(self, acts, pred, i, d_tool, phases, step0, part):
        end = len(acts)
        ph = list(phases or [])
        _gc = False
        for ps, name in ph:
            k = ps - int(step0)
            if k <= i:
                continue
            if name.startswith('release') and name.endswith(part):
                _gc = True
                continue
            if _gc:
                end = k
                break
        _hc = [np.asarray(pred[j][2], float) for j in range(len(pred))]
        _dc = _hc[i - 1].copy()
        _ac = []
        _fc = _dc.copy()
        for j in range(i, end):
            p, _8b = self.robot.tcp(_hc[j])
            _ec, ok = self.robot.ik(p - _8b @ d_tool, _8b, _fc, iters=60)
            if not ok:
                self.log('[agent] in-hand shift: IK failed, plan kept')
                return (acts, pred)
            _ac.append(_ec)
            _fc = _ec
        _bc, _cc = (list(acts), list(pred))
        last = _dc
        for _9b, j in enumerate(range(i, end)):
            _ec = _ac[_9b]
            _bc[j] = (list(_ec - last), acts[j][1])
            dq = _ec - _hc[j]
            _cc[j] = (np.asarray(pred[j][0], float) + dq, pred[j][1], _ec)
            last = _ec
        for _9b, j in enumerate(range(end, min(len(acts), end + 10))):
            w = 1.0 - (_9b + 1) / 10.0
            _ec = _hc[j] + w * (_ac[-1] - _hc[end - 1]) if _ac else _hc[j]
            _bc[j] = (list(_ec - last), acts[j][1])
            _cc[j] = (np.asarray(pred[j][0], float) + (_ec - _hc[j]), pred[j][1], _ec)
            last = _ec
        if end + 10 < len(acts):
            j = end + 10
            _bc[j] = (list(_hc[j] - last), acts[j][1])
        self.log(f'[agent] in-hand shift applied to plan steps {i}-{end}')
        return (_bc, _cc)

    def _twin_place_errs(self, world, pr, step, actions, ordered):
        from .twin import replay, safe_name
        env, names = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
        if env is None:
            return (None, False)
        ok = replay(env, actions)
        _ic = {}
        for _kc, seat in world.goals:
            _lc = seat.split('+')[0]
            _mc = names.get(_kc)
            if _mc is None or _lc not in env.seats or env.seats[_lc].kind == 'tray':
                continue
            _jc = env.part_pose(_mc)[0][:2]
            _ic[_mc] = np.asarray(_jc, float) - np.asarray(env.seats[_lc].xy, float)
            _nc = getattr(self, '_truth_env', None)
            if os.environ.get('RCP_RETARGET_ORACLE') == '1' and _nc is not None and (_lc in _nc.seats):
                _ic[_mc] = _ic[_mc] + np.asarray(env.seats[_lc].xy, float) - np.asarray(_nc.seats[_lc].xy, float)
        return (_ic, ok)

    def _shift_base(self, acts, pred, a, end, d):
        _vc = [np.asarray(pred[j][2], float) for j in range(len(pred))]
        _rc, _sc = (list(acts), list(pred))
        last = _vc[a - 1].copy() if a > 0 else _vc[0] - np.asarray(acts[0][0], float)
        _uc = last.copy()
        _qc = []
        for j in range(a, end):
            w = min(1.0, (j - a + 1) / 10.0)
            p, _oc = self.robot.tcp(_vc[j])
            _tc, ok = self.robot.ik(p - w * np.array([d[0], d[1], 0.0]), _oc, _uc, iters=60)
            if not ok:
                return None
            _qc.append(_tc)
            _uc = _tc
        for _pc, j in enumerate(range(a, end)):
            _tc = _qc[_pc]
            _rc[j] = (list(_tc - last), acts[j][1])
            _sc[j] = (np.asarray(pred[j][0], float) + (_tc - _vc[j]), pred[j][1], _tc)
            last = _tc
        for _pc, j in enumerate(range(end, min(len(acts), end + 10))):
            w = 1.0 - (_pc + 1) / 10.0
            _tc = _vc[j] + w * (_qc[-1] - _vc[end - 1])
            _rc[j] = (list(_tc - last), acts[j][1])
            _sc[j] = (np.asarray(pred[j][0], float) + (_tc - _vc[j]), pred[j][1], _tc)
            last = _tc
        if end + 10 < len(acts):
            j = end + 10
            _rc[j] = (list(_vc[j] - last), acts[j][1])
        return (_rc, _sc)

    def _retarget(self, plan, world, pr, step0):
        _wc = float(os.environ.get('RCP_RETARGET_MIN', '0.0003'))
        "RCP_RETARGET: the twin's own placement residual (where the replayed plan leaves each seated part vs its\n        seat) is removed by shifting that part's transit + release by minus the residual. Kept only when a\n        re-replay of the shifted plan succeeds and shrinks the largest residual (a bad shift never runs)."
        import time as _t
        if not plan.get('success') or plan.get('checkpoint') or self.budget_left() < 15.0:
            return plan
        _5c = _t.time()
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        acts, pred = (list(plan['actions']), list(plan['pred']))
        errs, ok = self._twin_place_errs(world, pr, step0, acts, ordered)
        if not errs or not ok:
            return plan
        ph = list(plan.get('phases') or [])
        _3c = int(step0)
        _0c, _1c, shifted = (acts, pred, [])
        for _4c, e in errs.items():
            n = float(np.linalg.norm(e))
            if not _wc < n < 0.003:
                continue
            a = end = None
            for _xc, (ps, name) in enumerate(ph):
                if name == f'transit {_4c}':
                    a = ps - _3c
                if name == f'release {_4c}' and a is not None:
                    end = ph[_xc + 1][0] - _3c if _xc + 1 < len(ph) else len(acts)
            if a is None or end is None or (not 0 < a < end <= len(acts)):
                continue
            r = self._shift_base(_0c, _1c, a, end, e)
            if r is None:
                continue
            _0c, _1c = r
            shifted.append((_4c, np.round(e * 1000, 2).tolist()))
        if not shifted:
            return plan
        errs2, _2c = self._twin_place_errs(world, pr, step0, _0c, ordered)
        _yc = max((float(np.linalg.norm(e)) for e in errs.values()))
        _zc = max((float(np.linalg.norm(e)) for e in (errs2 or {}).values()), default=9.9)
        keep = bool(_2c and errs2 and (_zc < 0.8 * _yc))
        self.log(f'[agent] retarget {shifted}: twin residual max {_yc * 1000:.2f} -> {_zc * 1000:.2f} mm, {('kept' if keep else 'dropped')} ({_t.time() - _5c:.1f}s)')
        if not keep:
            return plan
        out = dict(plan)
        out['actions'], out['pred'] = (_0c, _1c)
        return out

    def seatdbg(self, te):
        from .twin import safe_name
        if not getattr(self, '_last_plan', None):
            return
        plan, _9c = self._last_plan
        if not plan.get('final'):
            return
        for _8c, _cd in plan.get('goals') or []:
            _dd = _cd.split('+')[0]
            if _dd not in te.seats or _dd == 'tray':
                continue
            _ed = safe_name(_8c)
            pid = _9c.get(_8c)
            if _ed not in plan['final'] or pid is None:
                continue
            _ad = [te.part_pose(n)[0] - np.array([0, 0, 0.187]) for n in te.part_body if te._parts[n].part.part_id == pid]
            if not _ad:
                continue
            tf = plan['final'][_ed]
            _bd = min(_ad, key=lambda v: np.linalg.norm(v[:2] - tf[:2]))
            if pid.startswith('bolt'):
                _6c = min((n for n in te.part_body if te._parts[n].part.part_id == pid), key=lambda n: np.linalg.norm(te.part_pose(n)[0][:2] - np.array([0, 0, 0.187])[:2] - tf[:2]))
                pts = te.bolt_points(_6c)
                _7c = np.array(te.seats[_dd].xy, float)
                tilt = math.degrees(te._tilt(_6c))
                print(f'BOLTDBG {pid} {_dd}: tilt {tilt:.2f} deg, tip off {np.linalg.norm(pts['tip'][:2] - _7c) * 1000:.2f} mm, head off {np.linalg.norm(pts['under_head'][:2] - _7c) * 1000:.2f} mm, under_head z {(pts['under_head'][2] - te.seats[_dd].top_z) * 1000:.2f} mm above top', flush=True)
            ps = plan['final']['_seats'][_dd]
            _fd = np.array(te.seats[_dd].xy, float)
            print(f'SEATDBG {pid} {_dd}: seat_err {np.round((ps - _fd) * 1000, 1).tolist()} twin_place {np.round((tf[:2] - ps) * 1000, 1).tolist()} real_vs_twin {np.round((_bd[:2] - tf[:2]) * 1000, 1).tolist()} total {np.round((_bd[:2] - _fd) * 1000, 1).tolist()} mm', flush=True)
    FORCE_SOFT = 135.0

    def _twin_plan(self, world, pr, step, tried):
        plan = self._twin_plan_g(world, pr, step, tried)
        if plan is not None and plan.get('success') and (os.environ.get('RCP_PLACEFIX', '0') == '1'):
            plan = self._placefix(plan, world, pr, step)
        return plan

    def _placefix(self, plan, world, pr, step):
        import copy
        import dataclasses
        from .twin import generic_expert, safe_name
        _jd = plan.get('final') or {}
        seats = _jd.get('_seats') or {}
        offs = {}
        for _kd, _ld in plan.get('goals') or []:
            _md = _ld.split('+')[0]
            _nd = safe_name(_kd)
            if _md in seats and _md != 'tray' and (_nd in _jd):
                offs[_md] = (_nd, np.asarray(_jd[_nd][:2], float) - seats[_md])
        bad = {k: v for k, v in offs.items() if 0.0005 < np.linalg.norm(v[1]) < 0.006}
        if not bad or self.budget_left() < 15.0:
            return plan
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        w = copy.copy(world)
        w.goals = plan['goals']
        env, _gd = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
        if env is None:
            return plan
        true_xy = {k: np.array(env.seats[k].xy, float) for k in bad}
        for k, (_tn, o) in bad.items():
            env.seats[k] = dataclasses.replace(env.seats[k], xy=tuple((float(v) for v in true_xy[k] - o)))
        alt = self.twin.plan(env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        self.twin.ex._c_checkpoints = True
        if not (alt['success'] or alt.get('checkpoint')) or alt['err']:
            pass
        _id = alt.get('final') or {}
        before = sum((np.linalg.norm(o) for _tn, o in bad.values()))
        after = 0.0
        for k, (_nd, _hd) in bad.items():
            if _nd not in _id:
                return plan
            after += float(np.linalg.norm(np.asarray(_id[_nd][:2], float) - true_xy[k]))
        self.log(f'[agent] place fix: seat offsets {before * 1000:.1f} -> {after * 1000:.1f} mm (sum), alt success {alt['success']}, err {alt['err']}')
        if alt['err'] or not alt['actions'] or after >= 0.7 * before or (not alt['success'] and (not alt.get('checkpoint'))):
            return plan
        alt['goals'] = plan['goals']
        alt['final'] = dict(_id, _seats=dict(_id.get('_seats', {}), **true_xy))
        return alt

    def _twin_plan_g(self, world, pr, step, tried):
        plan = self._twin_plan_raw(world, pr, step, tried)
        if plan is None or plan.get('force', 0.0) <= self.FORCE_SOFT or (not plan.get('goals')) or (os.environ.get('RCP_GENTLE', '1') != '1') or (self.budget_left() < 15.0):
            return plan
        import copy
        from .twin import generic_expert, gentle
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        w = copy.copy(world)
        w.goals = plan['goals']
        env, _od = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
        if env is None:
            return plan
        with gentle(self.twin.ex):
            alt = self.twin.plan(env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        self.twin.ex._c_checkpoints = True
        self.log(f'[agent] twin force {plan['force']:.0f} N: gentle plan force {alt.get('force', 0):.0f} N, success {alt['success']}, checkpoint {alt.get('checkpoint')}')
        _pd = alt['success'] and (plan['success'] or plan.get('checkpoint')) or (alt.get('checkpoint') and plan.get('checkpoint'))
        if _pd and alt.get('force', 1000000000.0) < plan['force'] and (not alt['err']):
            alt['goals'] = plan['goals']
            return alt
        return plan

    def _try_side_insert(self, plan, world, pr, step, ordered, expert):
        if plan.get('checkpoint') != 'bolt laid down' or self.robot.real_cam or getattr(self, '_real_off', None) or (self.budget_left() < 30.0) or (os.environ.get('RCP_SIDE_INSERT', '0') != '1'):
            return plan
        from .twin import safe_name
        m16_names = {safe_name(n): n for n, seat in world.goals if n in world.parts and world.parts[n].part_id == 'bolt_m16x50' and seat.startswith('bore')}
        target = next((m16_names[n] for _, phase in plan['phases'] for n in m16_names if phase == f'laydown {n}'), None)
        if target is None:
            return plan
        key = (self.episode, tuple(world.goals))
        if getattr(self, '_last_side_try', None) == key:
            return plan
        self._last_side_try = key
        env, _ = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
        if env is None:
            return plan

        def side_expert(ctl):
            ctl.try_side_grasp = True
            expert(ctl)
        alt = self.twin.plan(env, side_expert)
        if not alt['success'] or alt['err'] or alt['force'] > 90.0:
            return plan
        phases = [phase for _, phase in alt['phases']]
        if f'side shank {safe_name(target)}' not in phases or any((p.startswith('retry') for p in phases)):
            return plan
        if self._robust(alt, world, pr, step, ordered, side_expert, verify_bolt=target) is None:
            return plan
        self.log(f'[agent] M16 side insert: one grasp, {len(alt['actions'])} steps, peak {alt['force']:.0f} N')
        alt['goals'], alt['ctx'] = (plan['goals'], plan['ctx'])
        return alt

    def _twin_plan_raw(self, world, pr, step, tried):
        import copy
        import time as _t
        from .twin import generic_expert
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        expert = generic_expert(self.twin.ex, self.twin.el, ordered=ordered)
        self.twin.ex._c_nut_nock = os.environ.get('RCP_NUT_NOCK', '0') == '1' and (not self.robot.real_cam)
        self.twin.ex._c_nut_skew = os.environ.get('RCP_NUT_SKEW', '0') == '1' and (not self.robot.real_cam)
        self.twin.ex._c_bolt_nock = os.environ.get('RCP_BOLT_NOCK', '0') == '1' and (not self.robot.real_cam)
        goals_all = list(world.goals)
        if ordered:
            options = [goals_all] + ([goals_all[:1]] if len(goals_all) > 1 else [])
            if len(goals_all) > 1 and tuple(goals_all[:1]) in tried | {tuple(goals_all)} and (self._reloc_count(goals_all[0][1]) >= 2):
                options += [[g] for g in goals_all[1:]]
        else:
            options = [goals_all] + ([[g] for g in goals_all] if len(goals_all) > 1 else [])
        fallback, best = (None, None)
        _vd = _t.time()
        cap = max(2.0, min(12.0, self.budget_left() - 10.0))
        for goals in options:
            if _t.time() - _vd > cap:
                self.log('[agent] planning time guard hit')
                break
            w = copy.copy(world)
            w.goals = goals
            env, _rd = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if env is None:
                continue
            _wd = _t.time()
            plan = self.twin.plan(env, expert)
            plan['goals'] = goals
            plan['ctx'] = (w, dict(joint_pos=list(pr['joint_pos']), gripper=float(pr['gripper'])), self.motion.target.copy(), int(step), ordered)
            self.log(f'[agent] twin plan {goals}: {len(plan['actions'])} steps, success {plan['success']}, err {plan['err']}, {_t.time() - _wd:.1f}s, force {plan.get('force', 0):.0f} N')
            if not plan['success'] and (not plan.get('checkpoint')) or os.environ.get('RCP_FORCEDBG') == '1':
                self.log(f'[agent] twin phases {str(plan.get('phases'))[-300:]}')
            if os.environ.get('RCP_PHASEDBG') == '1':
                self.log(f'[agent] phasedbg {plan.get('phases')}')
            if plan.get('checkpoint'):
                self.log(f'[agent] twin checkpoint: {plan['checkpoint']}')
                return self._try_side_insert(plan, w, pr, step, ordered, expert)
            if plan['success']:
                if goals == options[0]:
                    self._robust_base = None
                    rb = self._robust(plan, w, pr, step, ordered, expert)
                    if getattr(self.twin.ex, '_c_nut_nock', False) and os.environ.get('RCP_NUT_NOCK_RB', '0') == '1' and (self._robust_base is not None) and (self._robust_base[0] < self._robust_base[1]) and any((str(ph).startswith('topple') for _s, ph in plan.get('phases') or [])):
                        self.twin.ex._c_nut_nock = False
                        _sd, _qd = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                        if _sd is not None:
                            p2 = self.twin.plan(_sd, expert)
                            p2['goals'] = goals
                            p2['ctx'] = plan['ctx']
                            if p2.get('checkpoint'):
                                self.log(f'[agent] nut topple plan not robust ({self._robust_base[0]}/{self._robust_base[1]}): checkpoint after the topple instead')
                                return self._try_side_insert(p2, w, pr, step, ordered, expert)
                    rb.setdefault('goals', goals)
                    return rb
                if ordered:
                    return plan
                if best is None:
                    best = plan
            elif tuple(goals) not in tried and fallback is None and plan['actions']:
                fallback = (tuple(goals), plan)
        if best is None and _t.time() - _vd < cap and (os.environ.get('RCP_HOMEFIRST', '1') == '1'):
            w = copy.copy(world)
            w.goals = options[0]
            env, _rd = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if env is not None:
                el = self.twin.el

                def home_first(ctl, _x=expert, _el=el):
                    import numpy as _np
                    ctl.joint_move(_np.array(_el.HOME_Q, float), grip=1.0)
                    _x(ctl)
                plan = self.twin.plan(env, home_first)
                plan['goals'] = options[0]
                self.log(f'[agent] twin plan from HOME {options[0]}: {len(plan['actions'])} steps, success {plan['success']}, err {plan['err']}')
                if plan.get('checkpoint') or plan['success']:
                    return plan
        if best is not None:
            if best.get('goals') and best['goals'][0] != goals_all[0] and (os.environ.get('RCP_RELOC', '1') == '1') and (self._reloc_count(goals_all[0][1]) < 2):
                _ud = self._relocate_plan(world, pr, step)
                if _ud is not None:
                    return _ud
            return best
        from .twin import perturb_world, replay
        rng = np.random.default_rng(int(step) + 11)
        for _ in range(4):
            if _t.time() - _vd > cap + 3.0 or self.budget_left() < 15.0:
                break
            _xd = perturb_world(world, rng)
            _xd.goals = options[0]
            env, _ = self.twin.build(_xd, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if env is None:
                continue
            alt = self.twin.plan(env, expert)
            if not alt['success']:
                continue
            w = copy.copy(world)
            w.goals = options[0]
            _td, _ = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if _td is not None and replay(_td, alt['actions']):
                alt['goals'] = options[0]
                self.log('[agent] plan from a perturbed twin also holds in the nominal twin')
                return alt
        del fallback
        return None

    def _run_live(self, world, goals, obs):
        import copy
        from .twin import LiveRun, generic_expert
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        w = copy.copy(world)
        w.goals = goals
        _0d = obs['proprio']
        env, _ = self.twin.build(w, _0d['joint_pos'], _0d['gripper'], self.motion.target, obs.get('step', 0), ordered=ordered)
        if env is None:
            return None
        run = LiveRun(self.twin, env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        _yd, _zd = ([], 0)
        try:
            while True:
                kind, *rest = run.next_item()
                if kind == 'act':
                    d, g = rest[0]
                    self.motion.target = self.motion.target + np.clip(np.asarray(d, float), -0.05, 0.05)
                    self.motion.grip = float(g)
                    _yd.append((d, g))
                    if len(_yd) >= 16:
                        yield _yd
                        _yd = []
                elif kind == 'sync':
                    _zd += 1
                    if _yd:
                        yield _yd
                        _yd = []
                    obs = (yield _b)
                    run.give_obs(obs)
                else:
                    _1d = rest[0]
                    if _yd:
                        yield _yd
                    self.log(f'[agent] live run done: twin success {_1d['success']} checkpoint {_1d['checkpoint']} err {_1d['err']} diverged {_1d.get('diverged')} (syncs {_zd})')
                    if _1d.get('checkpoint'):
                        _1d['success'] = True
                    return _1d
        finally:
            run.stop()

    def _robust(self, plan, world, pr, step, ordered, expert, k: int=3, verify_bolt=None):
        import time as _t
        from .twin import perturb_world, replay
        if self.budget_left() < 25.0:
            return None if verify_bolt is not None else plan
        _5d = _t.time()
        rng = np.random.default_rng(int(step) + 7)
        worlds = [perturb_world(world, rng) for _ in range(k)]
        if verify_bolt is not None:
            import copy
            from .robot import rot_y, rot_z
            for degrees in (-3.0, 3.0):
                w = copy.deepcopy(world)
                part = w.parts[verify_bolt]
                _2d = math.atan2(part.rot[1, 0], part.rot[0, 0])
                part.rot = rot_z(_2d) @ rot_y(math.radians(degrees)) @ rot_z(-_2d) @ part.rot
                worlds.append(w)
            for i, w in enumerate(worlds):
                if self.budget_left() < 25.0:
                    return None
                env, _ = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if env is None or not replay(env, plan['actions']) or env.safety_peaks['tcp_force_n'] > 90.0:
                    self.log(f'[agent] side grip rejected on pose check {i + 1}/{len(worlds)}')
                    return None
            return plan

        def score(p):
            n = 0
            for w in worlds:
                env, _ = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if env is not None and replay(env, p['actions']):
                    n += 1
            return n
        base = score(plan)
        self._robust_base = (base, k)
        best, _3d = (plan, base)
        if base < k:
            for w in worlds:
                if _t.time() - _5d > 8.0:
                    break
                env, _ = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if env is None:
                    continue
                alt = self.twin.plan(env, expert)
                if not alt['success'] or alt.get('checkpoint'):
                    continue
                n = score(alt)
                _4d, _ = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if _4d is not None and replay(_4d, alt['actions']) and (n > _3d):
                    best, _3d = (alt, n)
        self.log(f'[agent] robustness: plan holds in {base}/{k} perturbed twins; chosen {_3d}/{k} ({_t.time() - _5d:.1f}s)')
        if os.environ.get('RCP_SPEEDSEARCH', '1') == '1' and _3d == k and best.get('success') and (not best.get('checkpoint')) and (self.budget_left() > 25.0):
            best = self._speed_search(best, world, pr, step, ordered, expert, score, k)
        if os.environ.get('RCP_RETIME', '0') == '1' and _3d == k and best.get('success') and (not best.get('checkpoint')) and (self.budget_left() > 20.0):
            try:
                best = self._retime(best, world, pr, step, ordered, score, k)
            except Exception as exc:
                self.log(f'[agent] retime failed: {exc!r}'[:200])
        return best
    RETIME_LEVELS = [dict(empty=(99.0, 0.0), carry=(1.5, 0.5), contact=(1.0, 1.0), H=8), dict(empty=(99.0, 0.0), carry=(1.25, 1.0), contact=(1.0, 1.0), H=8), dict(empty=(99.0, 0.0), carry=(1.0, 1.0), contact=(1.0, 1.0), H=10)]
    RETIME_EMPTY = ('approach', 'retreat', 'home', 'recentre approach')
    RETIME_CARRY = ('transit',)

    def _retime_actions(self, plan, step0, level):
        acts = plan['actions']
        N = len(acts)
        A = np.array([a_[0] for a_ in acts], float)
        G = np.array([a_[1] for a_ in acts], float)
        start = np.asarray(self.motion.target, float)
        T = start + np.cumsum(A, axis=0)
        cls = np.full(N, 2)
        ph = list(plan.get('phases') or [])
        for _7d, (ps, name) in enumerate(ph):
            a_ = max(0, ps - int(step0))
            _6d = max(0, ph[_7d + 1][0] - int(step0) if _7d + 1 < len(ph) else N)
            if str(name).startswith(self.RETIME_EMPTY):
                cls[a_:_6d] = 0
            elif str(name).startswith(self.RETIME_CARRY):
                cls[a_:_6d] = 1
        par = [level['empty'], level['carry'], level['contact']]
        m = np.array([par[c][0] for c in cls])
        keep = np.array([par[c][1] for c in cls])
        H = level['H']
        dq = np.abs(A).max(axis=1)
        v = np.array([self.robot.flange_speed(T[i], A[i]) for i in range(N)])
        _9d = np.maximum(dq / 0.047, v / 0.5)
        moving = dq > 1e-05
        _8d = np.zeros(N, bool)
        for i in np.nonzero(np.abs(np.diff(G, prepend=G[0])) > 0.001)[0]:
            _8d[max(0, i - 1):i + H] = True
        d = np.where(moving, np.minimum(1.0, np.maximum(_9d, 1.0 / m)), keep)
        d[_8d] = 1.0
        tau = np.concatenate([[0.0], np.cumsum(d)])
        total = float(tau[-1])
        n = max(1, int(math.ceil(total - 1e-09)))
        ticks = np.linspace(0.0, total, n + 1)[1:]
        Tf = np.vstack([start, T])
        newT = np.column_stack([np.interp(ticks, tau, Tf[:, j]) for j in range(6)])
        idx = np.clip(np.searchsorted(tau, ticks - 1e-09, side='left') - 1, 0, N - 1)
        newA = np.diff(np.vstack([start, newT]), axis=0)
        out = [([float(x) for x in newA[i]], float(G[idx[i]])) for i in range(n)]
        _ae = max((self.robot.flange_speed(newT[i], newA[i]) for i in range(n)))
        remap = lambda i: int(step0) + int(min(n, math.floor(tau[min(max(i, 0), N)] / max(total, 1e-09) * n)))
        phases = [(remap(ps - int(step0)), name) for ps, name in ph]
        return (out, phases, float(_ae), float(np.abs(newA).max()))

    def _retime(self, plan, world, pr, step, ordered, score, k):
        import time as _t
        from .twin import replay_rec
        _ie = _t.time()
        _he = len(plan['actions'])
        tol = float(os.environ.get('RCP_RETIME_TOL', '0.0008'))
        for _ge, level in enumerate(self.RETIME_LEVELS):
            if _t.time() - _ie > 12.0 or self.budget_left() < 20.0:
                break
            acts, phases, _je, _fe = self._retime_actions(plan, step, level)
            if len(acts) > _he - max(4, int(0.04 * _he)) or _je >= 0.53 or _fe > 0.0491:
                continue
            env, _ = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if env is None:
                continue
            r = replay_rec(env, acts)
            if not r['success'] or r['force'] > max(plan.get('force', 0), 135.0):
                continue
            f0, f1 = (plan.get('final') or {}, r['final'])
            _ce = max([float(np.linalg.norm(np.asarray(f1[n_]) - np.asarray(f0[n_]))) for n_, _s in plan.get('goals') or [] if n_ in f0 and n_ in f1] or [0.0])
            if _ce > tol and (not all((sg in ('tray', 'tray:standing') for _n, sg in plan.get('goals') or []))):
                continue
            alt = dict(plan)
            alt.update(actions=r['actions'], pred=r['pred'], phases=phases, final=dict(r['final'], _seats=f0.get('_seats', {})), force=r['force'], inhand=[], fcap=min(0.55, max(plan.get('fcap', type(self).FLANGE_CAP), _je + 0.02)))
            if score(alt) < k:
                continue
            from .twin import perturb_world
            _ke = perturb_world(world, np.random.default_rng(int(step) + 11))
            fin = []
            for _be in (plan['actions'], alt['actions']):
                _ee, _ = self.twin.build(_ke, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                fin.append(replay_rec(_ee, _be)['final'] if _ee is not None else {})
            _de = max([float(np.linalg.norm(np.asarray(fin[1][n_]) - np.asarray(fin[0][n_]))) for n_, _s in plan.get('goals') or [] if n_ in fin[0] and n_ in fin[1]] or [0.0])
            if _de > tol and (not all((sg in ('tray', 'tray:standing') for _n, sg in plan.get('goals') or []))):
                continue
            self.log(f'[agent] retime level {_ge}: {_he} -> {len(alt['actions'])} steps (peak flange {_je:.2f} m/s, final shift {1000 * _ce:.2f} mm, force {r['force']:.0f} N, holds {k}/{k}, {_t.time() - _ie:.1f}s)')
            return alt
        self.log(f'[agent] retime: no faster plan held ({_t.time() - _ie:.1f}s)')
        return plan
    SPEED_PROFILES = [(0.55, dict(corner_tol=0.06, servo_max_high=6, v_near=0.32, approach_h=0.045, lift_h=0.06)), (0.55, dict(corner_tol=0.05, servo_max_high=8)), (0.52, dict())]
    IDLE_PROFILES = [(0.52, dict(close_steps=5, open_steps=3, servo_max_high=6, servo_max_pre=20, servo_max_ins=15, corner_tol=0.05)), (0.52, dict(close_steps=6, open_steps=3, servo_max_high=8, servo_max_pre=30, servo_max_ins=20))]

    def _speed_search(self, plan, world, pr, step, ordered, expert, score, k):
        import time as _t
        from . import twin as T
        _pe = _t.time()
        P = self.twin.ex.P
        _ne = T.FLANGE_CAP
        profiles = list(self.SPEED_PROFILES)
        if os.environ.get('RCP_IDLETRIM', '0') == '1':
            profiles = self.IDLE_PROFILES + profiles
        if os.environ.get('RCP_FLIP0', '0') == '1' and plan.get('stand_tilt') and (not self.robot.real_cam) and hasattr(P, 'stand_flip'):
            profiles = [(c_, dict(kn_, stand_flip=0)) for c_, kn_ in profiles] + profiles
        for cap, knobs in profiles:
            if _t.time() - _pe > 8.0 or self.budget_left() < 25.0:
                break
            old = {k_: getattr(P, k_) for k_ in knobs}
            try:
                T.FLANGE_CAP = cap
                for k_, _re in knobs.items():
                    setattr(P, k_, type(old[k_])(_re))
                env, _ = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if env is None:
                    continue
                alt = self.twin.plan(env, expert)
            finally:
                T.FLANGE_CAP = _ne
                for k_, _re in old.items():
                    setattr(P, k_, _re)
            if not alt['success'] or alt.get('checkpoint') or len(alt['actions']) >= len(plan['actions']) - 3:
                continue
            if alt.get('force', 0) > max(plan.get('force', 0), 135.0):
                continue
            _oe = np.asarray(self.motion.target, float)
            _se = 0.0
            for _me, _le, _qe in alt['pred']:
                _se = max(_se, self.robot.flange_speed(_qe, np.asarray(_qe) - _oe))
                _oe = np.asarray(_qe, float)
            if _se >= 0.53:
                continue
            n = score(alt)
            if n < k:
                continue
            alt['fcap'] = min(0.55, max(cap, _se + 0.02))
            alt['goals'] = plan.get('goals')
            self.log(f'[agent] speed search{(' flip0' if knobs.get('stand_flip') == 0 else '')}: {len(plan['actions'])} -> {len(alt['actions'])} steps (cap {cap}, peak flange {_se:.2f} m/s, holds {n}/{k}, {_t.time() - _pe:.1f}s)')
            return alt
        return plan

    def _f3_retype(self, plan, i, g):
        from .twin import safe_name
        w0 = plan['ctx'][0]
        s0 = plan['ctx'][3]
        ph = list(plan.get('phases') or [])
        close = [nm[len('close '):] for ps, nm in ph if nm.startswith('close ') and ps - s0 < i]
        if not close:
            return
        _ue = [n for n in w0.parts if safe_name(n) == close[-1]]
        if not _ue or w0.parts[_ue[0]].part_id not in ('nut_m24', 'nut_m30', 'nut_m36'):
            return
        name = _ue[0]
        _we = ['nut_m24', 'nut_m30', 'nut_m36']
        cur = w0.parts[name].part_id
        k = _we.index(cur)
        _te = plan['pred'][i - 1][1]
        if g > _te:
            best = 'nut_m36' if g >= 0.47 else _we[min(2, k + 1)]
        else:
            best = _we[max(0, k - 1)]
        if best == cur:
            return
        pos = w0.parts[name].pos
        perc = self.perceiver
        reg = getattr(perc, 'registry', {}) or {}
        for rp in reg.values():
            if np.linalg.norm(rp.pos[:2] - pos[:2]) < 0.03:
                rp.part_id = best
        others = [rp for rp in reg.values() if rp.part_id == cur and np.linalg.norm(rp.pos[:2] - pos[:2]) >= 0.03]
        spec = getattr(perc, 'goal_spec', None)
        seat = next((sg for n_, sg in plan.get('goals') or [] if n_ == name), None)
        if spec and (not others):
            for _ve, (_xe, pid) in enumerate(spec):
                if pid == cur and (seat is None or _xe == seat):
                    spec[_ve] = (G.PART_SEAT[best] if _xe in G.SEAT_PART else _xe, best)
                    break
        self.log(f'[agent] {name} is {best}, not {cur} (grip {g:.2f} vs {_te:.2f}): retyped' + ('' if others else ', its goal follows'))

    def press_seats(self, world):
        spec = getattr(self.perceiver, 'goal_spec', None) or []
        seats = G.seats(world.fixture)
        for _1e, pid in spec:
            if _1e not in seats or _1e == 'tray':
                continue
            st = seats[_1e]
            k = G.KIT[pid]
            if k['shape'] == 'bolt':
                top = st.top_z - G.head_sink(pid, st) + k['hh']
            elif k['shape'] == 'nut':
                top = st.floor_z + k['th']
            else:
                top = st.top_z + k['th']
            reach = GR.depth_for_gap(0.0) + GR.PAD_HALF
            _0e, _ye = self.motion.pose()
            yaw = math.atan2(_ye[1, 1], _ye[0, 1])
            _ze = topdown_R(yaw)
            try:
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.05]), _ze, vmax=0.8, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.004]), _ze, vmax=0.1, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach - 0.001]), _ze, vmax=0.02, grip=0.0)
                yield self.motion.hold(4, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.06]), _ze, vmax=0.4, grip=0.0)
            except IKError:
                continue
        yield self.motion.hold(2, grip=1.0)

    def _trayfix_on(self) -> bool:
        return os.environ.get('RCP_TRAYFIX', '0') == '1' and (not self.robot.real_cam)

    def _trayfix_sweep(self, world):
        spec = getattr(self.perceiver, 'goal_spec', None) or []
        if not any((st_ == 'tray' and str(pid).startswith('bolt') for st_, pid in spec)):
            return False
        ep = getattr(self, '_placed_ep', None)
        done = self.__dict__.setdefault('_trayfix_done', {}).setdefault(ep, [])
        if len(done) >= 2:
            return False
        tray = G.seats(world.fixture)['tray']
        c = np.asarray(tray.xy, float)[:2]
        _df = np.array([math.cos(tray.yaw), math.sin(tray.yaw)])
        _af = np.array([-_df[1], _df[0]])
        h0, h1 = (float(tray.half[0]), float(tray.half[1]))
        _8e = []
        for r in getattr(self.perceiver, 'goalres', None) or []:
            if r.get('kind') != 'extra':
                continue
            d = np.asarray(r['xy'], float)[:2] - c
            u, v = (float(d @ _df), float(d @ _af))
            if -h0 - 0.04 < u < h0 and abs(v) < h1 + 0.04 and (not any((np.hypot(u - u2, v - v2) < 0.03 for u2, v2 in done))):
                _8e.append((int(r.get('px', 0)), u, v))
        if not _8e:
            self.log('[trayfix] tray goals look done, episode runs on, side views show nothing to push')
            return False
        _5e, u, v = max(_8e)
        _4e, _2e = self.motion.pose()
        _9e = math.atan2(_af[1], _af[0])
        yaw = _9e + round((math.atan2(_2e[1, 1], _2e[0, 1]) - _9e) / math.pi) * math.pi
        _3e = topdown_R(yaw)
        z = tray.top_z + 0.014 + GR.depth_for_gap(0.0) + GR.PAD_HALF
        if u + h0 <= h1 - abs(v):
            _gf = float(np.clip(v, -h1 + 0.02, h1 - 0.02))
            _6e, _7e = ((-h0 - 0.05, _gf), (-h0 + 0.045, _gf))
        else:
            _ef = 1.0 if v > 0 else -1.0
            _ff = float(np.clip(u, -h0 + 0.02, h0 - 0.04))
            _6e, _7e = ((_ff, _ef * (h1 + 0.05)), (_ff, _ef * (h1 - 0.05)))
        _bf = c + _df * _6e[0] + _af * _6e[1]
        _cf = c + _df * _7e[0] + _af * _7e[1]
        self.log(f'[trayfix] push at tray (u {u * 1000:.0f}, v {v * 1000:.0f}) mm: {np.round(_bf, 3).tolist()} -> {np.round(_cf, 3).tolist()}')
        done.append((u, v))
        try:
            yield self.motion.line(np.array([_bf[0], _bf[1], z + 0.09]), _3e, vmax=0.5, grip=0.0)
            yield self.motion.line(np.array([_bf[0], _bf[1], z]), _3e, vmax=0.2, grip=0.0)
            yield self.motion.line(np.array([_cf[0], _cf[1], z]), _3e, vmax=0.08, grip=0.0)
            yield self.motion.hold(3, grip=0.0)
            yield self.motion.line(np.array([_cf[0], _cf[1], z + 0.1]), _3e, vmax=0.4, grip=0.0)
        except IKError:
            self.log('[trayfix] push not reachable')
        yield self.motion.hold(2, grip=1.0)
        return True

    def _grasp_miss(self, plan, s0: int, i: int, world) -> None:
        from .twin import safe_name
        ph = [(ps, nm) for ps, nm in plan.get('phases') or [] if ps - s0 <= i and nm.startswith('close ')]
        if not ph:
            return
        sn = ph[-1][1][len('close '):]
        name = next((n_ for n_ in world.parts if safe_name(n_) == sn), None)
        if name is None:
            return
        p_ = world.parts[name]
        if p_.extra.get('pose') in ('leaning', 'standing'):
            return
        mem = self.perceiver._epmem()
        mem.misses = getattr(mem, 'misses', [])
        k = sum((1 for xy in mem.misses if np.linalg.norm(xy - p_.pos[:2]) < 0.03))
        mem.misses.append(np.asarray(p_.pos[:2], float).copy())
        self.log(f'[mem] grasp on {name} at {np.round(p_.pos[:2], 3).tolist()} closed on nothing (miss {k + 1})')
        if k + 1 >= 2:
            mem.ghost(p_.part_id, p_.pos, 0)
            self.log(f'[mem] {name} place is a ghost for the rest of the episode')

    def _lookyaw(self, world, pname):
        import copy
        import time as _t
        from .twin import generic_expert, safe_name
        obs = self.obs or {}
        _kf = obs.get('proprio')
        if self.twin is None or self.robot.real_cam or _kf is None or (self.budget_left() < 30.0):
            return None
        _mf = _t.time()
        step = int(obs.get('step', 0))
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        _if = self.twin.ex
        expert = generic_expert(_if, self.twin.el, ordered=ordered)
        _if._c_nut_nock = os.environ.get('RCP_NUT_NOCK', '0') == '1'
        _if._c_bolt_nock = os.environ.get('RCP_BOLT_NOCK', '0') == '1'
        _hf = _if.P
        flips = [None] + ([0] if os.environ.get('RCP_FLIP0', '0') == '1' and hasattr(_hf, 'stand_flip') else [])
        best = None
        for _jf in flips:
            old = getattr(_hf, 'stand_flip', None)
            try:
                if _jf is not None:
                    _hf.stand_flip = _jf
                env, names = self.twin.build(copy.copy(world), _kf['joint_pos'], _kf['gripper'], self.motion.target, step, ordered=ordered)
                if env is None:
                    continue
                pl = self.twin.plan(env, expert)
            finally:
                if _jf is not None:
                    _hf.stand_flip = old
            self.log(f'[agent] lookyaw plan flip {_jf}: {len(pl['actions'])} steps, success {pl['success']}, checkpoint {pl.get('checkpoint')}, err {str(pl.get('err'))[:80]}, stand {pl.get('stand_tilt')}')
            if os.environ.get('RCP_DBGFLIP') == '1' and getattr(env, 'last_eval', None) is not None:
                self.log(f'[lookyaw] flip {_jf} eval ' + str([(g.goal.part, g.pose_ok, g.released, g.at_rest, g.quality_limit if hasattr(g, 'quality_limit') else None) for g in env.last_eval.goals]) + f' final {[(k, np.round(v, 3).tolist()) for k, v in (pl.get('final') or {}).items() if k != '_seats']}' + f' phases {[nm for _s, nm in pl.get('phases') or []]}')
            if _jf is not None and (not pl.get('stand_tilt')):
                break
            if not (pl['success'] or pl.get('checkpoint')) or pl.get('err'):
                continue
            if best is None or len(pl['actions']) < len(best['actions']) - 3:
                best = pl
        _lf = None
        if best is not None:
            _nf = safe_name(pname)
            for ps, nm in best.get('phases') or []:
                if str(nm).startswith('close '):
                    i = int(ps) - step
                    if nm == f'close {_nf}' and 0 < i <= len(best['pred']):
                        _lf = float(best['pred'][i - 1][2][5])
                    break
        self.log(f'[agent] lookyaw {pname}: grasp wrist-3 {(None if _lf is None else round(_lf, 2))} (now {float(self.motion.target[5]):.2f}, {_t.time() - _mf:.1f}s)')
        return _lf

    def twin_script(self, obs):
        world = (yield from self._init_world(obs))
        self.world = world
        _wg = set()
        _kg = False
        fails: dict = {}
        _zf = self.fixer
        for _sf in range(14 if _zf is None or _zf.dry else 40):
            if self.budget_left() < 5.0:
                self.log(f'[agent] /act compute budget used ({self.act_time:.0f} s): holding')
                return
            if _zf is not None and _sf > 0 and _zf.check(int((self.obs or {}).get('step', 0))) and (not _zf.dry):
                fails.clear()
                _wg.clear()
                _kg = False
                for k_ in [k_ for k_ in self.__dict__.get('_divsig', {}) if k_[0] == getattr(self, '_placed_ep', None)]:
                    del self._divsig[k_]
                world = (yield from self._init_world((yield _b)))
                self.world = world
            if world.goals and fails:
                world.goals = sorted(world.goals, key=lambda g: fails.get(g[1], 0) >= 2)
                keep = [g for g in world.goals if fails.get(g[1], 0) < 3]
                if keep:
                    world.goals = keep
            ep = obs.get('episode_id') if isinstance(obs, dict) else None
            if getattr(self, '_placed_ep', None) != ep:
                self._placed_ep, self._placed = (ep, set())
            if os.environ.get('RCP_F1', '1') == '1':
                _wf = [g for g in world.goals if g[0].endswith('@last') and g[1] != 'on' and ((g[1], _d(g[0])) in self._placed)]
            else:
                _wf = [g for g in world.goals if g[0].endswith('@last') and g[1] in self._placed and (g[1] != 'on')]
            for n_, _pg in _wf:
                world.goals.remove((n_, _pg))
                world.parts.pop(n_, None)
                self.log(f'[agent] {n_} unseen but {_pg} was filled by a completed plan: goal done')
            if self._trayfix_on() and (not world.goals or getattr(self, '_trayfix_cov', None) == self._placed_ep) and (_sf > 0):
                self._trayfix_cov = None
                if (yield from self._trayfix_sweep(world)):
                    world = (yield from self._init_world((yield _b)))
                    self.world = world
                    continue
            if not world.goals:
                if _zf is not None:
                    _zf.idle()
                if _kg:
                    self.log('[agent] no goals left: re-check after a pause')
                    for k_ in list(fails):
                        fails[k_] = max(0, fails[k_] - 1)
                    yield self.motion.hold(16 * (10 if _zf is None or _zf.dry else 2), grip=1.0)
                    world = (yield from self._init_world((yield _b)))
                    self.world = world
                    continue
                self.log('[agent] seats look full but the episode runs on: look again')
                _kg = True
                world = (yield from self._init_world((yield _b)))
                self.world = world
                continue
            _eg = []
            _yg = os.environ.get('RCP_WASHFIX', '0') == '1' and bool(world.goals) and all((seat == 'on' for _n, seat in world.goals)) and (not self.robot.real_cam) and hasattr(self.perceiver, '_refine')
            if _yg:
                yield from self._wash_looks(world, _eg)
            for _3f, (_jg, seat) in enumerate([] if _yg else list(world.goals)):
                if _jg in world.parts and hasattr(self.perceiver, 'refine'):
                    _bg = getattr(self, '_lay_div', {}).get((getattr(self, '_placed_ep', None), seat), 0)
                    _9f = {'height': float(os.environ['RCP_REFINE_H'])} if os.environ.get('RCP_REFINE_H') else {}
                    _dg = os.environ.get('RCP_LEANFIT', '1') == '1' and _bg >= 1 and (world.parts[_jg].extra.get('pose') == 'leaning')
                    _yf = 'lean_fit' if _dg else 'lying' if _bg >= 2 else None
                    _zg = world.parts[_jg]
                    if _yf is None and os.environ.get('RCP_MV2', '0') == '1' and (_zg.extra.get('side_pose') == 'lying') and (_zg.extra.get('pose') == 'standing') and (not getattr(self, '_posealt', {}).get((getattr(self, '_placed_ep', None), seat))):
                        _yf = 'lying'
                        self.log(f'[mv2] {_jg}: side views say lying, wrist said standing: close look as lying')
                    if _yf is None and _zg.extra.get('lc_ok') and (os.environ.get('RCP_LEARNCORR', '0') == '1') and (os.environ.get('RCP_LC_SKIP', '1') == '1') and (not self.robot.real_cam) and (not getattr(self, '_posealt', {}).get((getattr(self, '_placed_ep', None), seat))) and (_bg == 0) and (fails.get(seat, 0) == 0) and (not _zg.part_id.startswith('bolt') or seat == 'tray' or os.environ.get('RCP_LC_SKIPBOLT', '0') == '1'):
                        self.log(f'[lc] {_jg}: confident from the survey view, no close look')
                        continue
                    if os.environ.get('RCP_LOOKYAW', '0') == '1' and _3f == 0 and (not self.robot.real_cam) and hasattr(self.perceiver, '_refine') and (str(seat).startswith('tray') or os.environ.get('RCP_LOOKYAW_ALL', '0') == '1'):
                        _lg = self._lookyaw(world, _jg)
                        if _lg is not None:
                            _9f = dict(_9f, q5=_lg)
                    st = (yield from self.perceiver.refine(self, _zg, force=_yf, **_9f))
                    nb = os.environ.get('RCP_NUTBIAS', '')
                    if nb and st.part_id.startswith('nut') and (not st.extra.get('on_edge')):
                        _uf, by = (float(v) for v in nb.split(':'))
                        st.pos = np.asarray(st.pos, float) - np.array([_uf, by, 0.0]) * 0.001
                    if getattr(self, '_posealt', {}).get((getattr(self, '_placed_ep', None), seat)) and st.part_id.startswith('bolt'):
                        alt = 'lying' if st.extra.get('pose') == 'standing' else 'standing'
                        if os.environ.get('RCP_LEANFIT', '1') == '1' and st.extra.get('pose') == 'leaning':
                            alt = 'lean_fit'
                        st = (yield from self.perceiver.refine(self, st, force=alt))
                        self.log(f'[agent] {_jg} re-measured as {alt}')
                    world.parts[_jg] = st
                    if st.extra.get('lost') and os.environ.get('RCP_F2', '1') == '1':
                        _eg.append((_jg, seat))
                    _5f = getattr(self.perceiver, 'goal_view_filled', set())
                    if _zf is not None and st.extra.get('retyped_from') and (seat in G.SEAT_PART) and (seat in _5f) and (G.PART_SEAT.get(st.part_id) not in _5f):
                        if _zf.has('gvtrust'):
                            st.part_id = G.SEAT_PART[seat]
                            st.extra.pop('retyped_from', None)
                            self.log(f'[fix] {_jg}: goal view seat {seat} kept over the re-measured size')
                        else:
                            _zf.gv_conflict()
                    if st.extra.get('retyped_from') and seat in G.SEAT_PART:
                        world.goals[_3f] = (_jg, G.PART_SEAT[st.part_id])
                        self.log(f'[agent] goal re-targeted: {_jg} is {st.part_id} -> {G.PART_SEAT[st.part_id]}')
            for g_ in _eg:
                _ag = self.__dict__.setdefault('_lost_n', {})
                _7f = (self._placed_ep, g_)
                if g_ in world.goals and (len(world.goals) > 1 or _ag.get(_7f, 0) < 2):
                    if len(world.goals) == 1:
                        _ag[_7f] = _ag.get(_7f, 0) + 1
                    world.goals.remove(g_)
                    self.log(f'[agent] {g_[0]} not found near its last place: goal set aside this round')
            if _eg and (not world.goals):
                if _zf is not None:
                    _zf.idle()
                yield self.motion.hold(16 * 4, grip=1.0)
                world = (yield from self._init_world((yield _b)))
                self.world = world
                continue
            if not _yg and any((seat == 'on' for _n, seat in world.goals)):
                bolts = [n for n, p in world.parts.items() if p.part_id.startswith('bolt') and (not p.extra.get('on_fixture'))]
                if bolts:
                    b = max(bolts, key=lambda n: G.KIT[world.parts[n].part_id]['L'])
                    st = (yield from self.perceiver.refine(self, world.parts[b], force='standing'))
                    st = (yield from self.perceiver.refine(self, st, force='standing'))
                    k = G.KIT[st.part_id]
                    _vg = k['L'] + k['hh']
                    st.rot = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
                    st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * _vg])
                    st.extra['pose'] = 'standing'
                    world.parts[b] = st
            if os.environ.get('RCP_ORACLE') and getattr(self, '_truth_env', None) is not None:
                self._oracle(world, 'final')
            obs = (yield _b)
            step0 = obs.get('step', 0)
            if os.environ.get('RCP_FORCEDBG') == '1':
                self.log('[agent] yaws ' + str([(n_, np.round(p_.pos[:2], 4).tolist(), round(math.degrees(math.atan2(p_.rot[1][0], p_.rot[0][0])), 1)) for n_, p_ in world.parts.items()]))
            from . import c2plan
            c2plan.OBSTACLES = [np.asarray(p_.pos[:2], float) for n_, p_ in world.parts.items() if p_.part_id not in G.TARGET_PARTS]
            plan = self._twin_plan(world, obs['proprio'], step0, _wg)
            if plan is None and os.environ.get('RCP_RELOC', '1') == '1':
                plan = self._relocate_plan(world, obs['proprio'], obs.get('step', 0))
            if plan is None:
                if _zf is not None:
                    _zf.plan_fail()
                self.log('[agent] no twin plan succeeds: escalate (skip that goal for now) and look again')
                for _n, sg in world.goals[:1]:
                    fails[sg] = fails.get(sg, 0) + 3
                _wg.clear()
                world = (yield from self._init_world((yield _b)))
                self.world = world
                continue
            if not self.reading_lag and os.environ.get('RCP_LIVE', '0') == '1' and plan.get('goals') is not None:
                _ng = (yield from self._run_live(world, plan['goals'], obs))
                if _ng is None or _ng.get('diverged') or (not _ng.get('success')):
                    for _n, sg in plan['goals'][:1]:
                        fails[sg] = fails.get(sg, 0) + 1
                p, _of = self.motion.pose()
                yield self.motion.hold(4, grip=1.0)
                try:
                    yield self.motion.line(p + np.array([0, 0, 0.1]), _of, vmax=0.6, grip=1.0)
                except IKError:
                    pass
                world = (yield from self._init_world((yield _b)))
                self.world = world
                continue
            if os.environ.get('RCP_RETARGET', '0') == '1' and self.twin is not None:
                try:
                    plan = self._retarget(plan, world, obs['proprio'], step0)
                except Exception as exc:
                    self.log(f'[agent] retarget failed: {exc!r}'[:200])
            acts, pred = (plan['actions'], plan['pred'])
            self.FLANGE_CAP = plan.get('fcap', type(self).FLANGE_CAP)
            self._last_plan = (plan, {n_: p_.part_id for n_, p_ in world.parts.items()})
            guard = np.zeros(len(acts), bool)
            if os.environ.get('RCP_GUARD', '1') == '1':
                ph = list(plan.get('phases') or [])
                _og = int(step0)
                for k_, (ps, name) in enumerate(ph):
                    _ig = ph[k_ + 1][0] if k_ + 1 < len(ph) else _og + len(acts)
                    _rf, _tf = (ps - _og, _ig - _og)
                    if name.startswith(('descend', 'seat', 'release', 'insert', 'place', 'laydown', 'topple')):
                        guard[max(0, _rf):max(0, _tf)] = True
                    elif name.startswith('transit'):
                        guard[max(0, _tf - 20):max(0, _tf)] = True
            checks = set()
            for k in range(1, len(acts)):
                if acts[k][1] < 0.05 and acts[k - 1][1] >= 0.05:
                    checks.add(min(len(acts), k + 8))
            ih = {c['i']: c for c in plan.get('inhand') or [] if 0 < c['i'] < len(acts)}
            if ih:
                acts, pred = (list(acts), list(pred))
            i = 0
            diverged = False
            _qg = False
            while i < len(acts):
                if i in ih:
                    _vf = ih.pop(i)
                    obs = (yield _b)
                    _0f = os.environ.get('RCP_INHAND_FIXED', '')
                    if _0f:
                        kind, _1f, _2f = _0f.split(':')
                        fix = np.array([float(_1f), float(_2f), 0.0]) * 0.001 if _vf['part'].startswith(kind) else None
                    else:
                        fix = self._inhand_offset(obs, _vf)
                        if os.environ.get('RCP_INHAND_MEASURE') == '1':
                            fix = None
                    if fix is not None:
                        acts, pred = self._shift_rest(acts, pred, i, fix, plan.get('phases'), step0, _vf['part'])
                n = min(16, len(acts) - i)
                if guard[i:i + n].any():
                    n = min(n, 4)
                _fg = [c for c in ih if i < c < i + n]
                if _fg:
                    n = min(_fg) - i
                _gg = [c for c in checks if i < c <= i + n]
                if _gg:
                    n = min(_gg) - i
                chunk = acts[i:i + n]
                for d, g in chunk:
                    self.motion._act(self.motion.target + np.asarray(d), g)
                self.motion.target = pred[i + n - 1][2].copy()
                yield chunk
                i += n
                _rgwas = obs
                _rgany = False
                obs = (yield _b)
                q = np.array(obs['proprio']['joint_pos'])
                g = obs['proprio']['gripper']
                if os.environ.get('RCP_REALGRIP', '0') == '1':
                    _rgw, _rgc, _rgn = (_rgwas['proprio']['gripper'], chunk[-1][1], 0)
                    while i in checks and _rgn < 28 and (abs(g - _rgw) > 0.005):
                        _rgw, _rgn = (g, _rgn + 2)
                        yield self.motion.hold(2, grip=_rgc)
                        obs = (yield _b)
                        q = np.array(obs['proprio']['joint_pos'])
                        g = obs['proprio']['gripper']
                    _rgraw, _rgtw = (g, pred[i - 1][1])
                    _rgfirm = i in checks and abs(g - _rgw) <= 0.005 and (g - _rgc > 0.03)
                    g = GR.either_scale(g, _rgc, _rgtw)
                    if _rgc < 0.05 and _rgraw - _rgc <= 0.03 and (_rgtw < 0.12):
                        _rgany = True
                    if i == n:
                        self._g_plan0 = _rgwas['proprio']['gripper']
                    if i not in checks:
                        _rgcm = [getattr(self, '_g_plan0', _rgwas['proprio']['gripper'])] + [a_[1] for a_ in acts[:i]]
                        _rgj = next((k_ for k_ in range(i, max(0, i - 40), -1) if abs(_rgcm[k_] - _rgcm[k_ - 1]) > 0.02), None)
                        if _rgj is not None and i - _rgj + 1 < abs(_rgcm[_rgj] - _rgcm[_rgj - 1]) / 0.04 + 4:
                            g = _rgtw
                            _rgany = True
                    if _rgfirm and plan.get('goals') and all((sg == 'tray' for _n, sg in plan['goals'])):
                        g = _rgtw
                        _rgany = True
                        self.log(f'[agent] tray goal: any firm grasp will do (gripper reads {_rgraw:.3f}, twin {_rgtw:.3f})')
                    if i in checks:
                        self.log(f'[agent] grasp check at plan step {i}: gripper reads {_rgraw:.3f}, taken as {g:.3f} (twin {_rgtw:.3f}), waited {_rgn} steps')
                _mg, _4f, _qf = pred[i - 1]
                _tg = 0.06 if i in checks else 0.1
                _ug = 0.025 if guard[i - 1] else 0.08
                if i in checks and _tg < abs(g - _4f) <= 0.1 and (g >= 0.12) and (os.environ.get('RCP_NUTTRAY_TOL', '0') == '1') and (not self.robot.real_cam) and (np.max(np.abs(q - _mg)) <= _ug):
                    from .twin import safe_name as _sn
                    _cl = [nm[len('close '):] for ps_, nm in plan.get('phases') or [] if nm.startswith('close ') and ps_ - int(step0) < i]
                    _pf = [n_ for n_, sg_ in plan.get('goals') or () if sg_ == 'tray' and _sn(n_) == (_cl[-1] if _cl else None) and (G.KIT.get(_d(n_), {}).get('shape') == 'nut')]
                    if _pf:
                        self.log(f'[agent] nut tray grasp: grip {g:.2f} vs {_4f:.2f} at plan step {i} holds {_pf[0]} (other nut size): carry on')
                        _tg = 0.1
                _lagm = abs(g - _4f) > _tg or np.max(np.abs(q - _mg)) > _ug
                if _lagm and self.reading_lag:
                    from .lag_reading import matching_age
                    _lage = pred[max(0, i - 1 - self.reading_lag):i - 1]
                    _lagm = matching_age(_lage, q, g, _ug, float('inf') if _rgany else _tg) is None
                if _lagm:
                    self.log(f'[agent] diverged at plan step {i}: grip {g:.2f} vs {_4f:.2f}, dq {np.max(np.abs(q - _mg)):.3f}')
                    diverged = True
                    if _zf is not None:
                        _zf.divergence(next((sg for _n, sg in (plan.get('goals') or [])[:1]), None), air=bool(i in checks and g < _4f - 0.08))
                    if hasattr(self.perceiver, '_rcache'):
                        self.perceiver._rcache = None
                    if os.environ.get('RCP_F3', '1') == '1' and i in checks and (g >= 0.12) and (abs(g - _4f) > _tg) and plan.get('ctx'):
                        try:
                            self._f3_retype(plan, i, g)
                        except Exception as exc:
                            self.log(f'[agent] grip size check failed: {exc!r}')
                    if os.environ.get('RCP_EPMEM', '0') == '1' and i in checks and (g < _4f - 0.08) and hasattr(self.perceiver, '_epmem'):
                        self._grasp_miss(plan, int(step0), i, world)
                    _rg = (tuple(plan.get('goals') or ()), i, plan.get('checkpoint'))
                    _xf = self.__dict__.setdefault('_divsig', {})
                    _xf[self._placed_ep, _rg] = _xf.get((self._placed_ep, _rg), 0) + 1
                    for _n, sg in (plan.get('goals') or [])[:1]:
                        fails[sg] = fails.get(sg, 0) + 1
                        if _xf[self._placed_ep, _rg] >= 2:
                            fails[sg] += 3
                            _hg = self.__dict__.setdefault('_posealt', {})
                            _hg[self._placed_ep, sg] = not _hg.get((self._placed_ep, sg), False)
                            self.log(f'[agent] same divergence twice ({sg} at step {i}): skip that goal this round and measure the bolt with the other pose (standing <-> lying)')
                        lean_miss = os.environ.get('RCP_LEANSIZE', '0') == '1' and g < 0.12 and (_4f > g + 0.08) and any((_d(n2).startswith('bolt') and world.parts.get(n2) is not None and (world.parts[n2].extra.get('pose') == 'leaning') for n2, _s2 in plan.get('goals') or ()))
                        if os.environ.get('RCP_DBGLEAN'):
                            self.log(f'[dbg] lean_miss {lean_miss} goals {plan.get('goals')} poses {[(n2, world.parts[n2].extra.get('pose') if n2 in world.parts else None) for n2, _ in plan.get('goals') or ()]}')
                        if plan.get('checkpoint') == 'bolt laid down' or lean_miss:
                            _cg = self.__dict__.setdefault('_lay_div', {})
                            _8f = {sg}
                            if os.environ.get('RCP_LEANFIT', '1') == '1':
                                _8f |= {sg2 for n2, sg2 in plan.get('goals') or () if _d(n2).startswith('bolt')}
                            for _6f in _8f:
                                _cg[self._placed_ep, _6f] = _cg.get((self._placed_ep, _6f), 0) + 1
                    break
            if _zf is not None and (not diverged) and (plan.get('success') or plan.get('checkpoint')):
                _zf.placed(int(obs.get('step', 0)))
            if os.environ.get('RCP_F1', '1') == '1':
                if not diverged and plan.get('success') and plan.get('goals') and (os.environ.get('RCP_PLACEDG', '1') == '1') and ({tuple(g_) for g_ in plan['goals']} >= {tuple(g_) for g_ in world.goals}):
                    self.log('[agent] plan covered all goals but the episode continues: no goal counted as placed')
                    _qg = os.environ.get('RCP_SETTLE_WAIT', '0') == '1' and (not self.robot.real_cam)
                    self._trayfix_cov = self._placed_ep
                    if _zf is not None:
                        _zf.idle()
                elif not diverged and plan.get('success') and plan.get('goals'):
                    self._placed.update(((sg, _d(n_)) for n_, sg in plan['goals']))
                elif diverged and plan.get('goals'):
                    for n_, sg in _c(plan, int(step0), i):
                        self._placed.add((sg, _d(n_)))
                        self.log(f'[agent] {n_} -> {sg} finished before the divergence: counted as placed')
            elif not diverged and plan.get('success') and plan.get('goals'):
                self._placed.update((sg for _n, sg in plan['goals']))
            self.FLANGE_CAP = type(self).FLANGE_CAP
            if not diverged and (not plan.get('checkpoint')):
                self.log('[agent] plan finished but episode continues: re-survey')
            if diverged and os.environ.get('RCP_RESYNC', '1') == '1':
                yield self.motion.joint_move(np.array(obs['proprio']['joint_pos']), grip=None)
            p, _of = self.motion.pose()
            yield self.motion.hold(4, grip=1.0)
            try:
                yield self.motion.line(p + np.array([0, 0, 0.1]), _of, vmax=0.3 if diverged else 0.6, grip=1.0)
            except IKError:
                pass
            if _qg:
                self.log('[agent] settle wait before the re-survey')
                yield self.motion.hold(int(os.environ.get('RCP_SETTLE_N', '16')), grip=1.0)
            obs = (yield _b)
            if os.environ.get('RCP_MV2', '0') == '1' and (not diverged) and plan.get('checkpoint') and plan.get('goals'):
                for n_, sg in _c(plan, int(step0), len(acts)):
                    self._placed.add((sg, _d(n_)))
            if os.environ.get('RCP_MV2', '0') == '1' and (not diverged) and plan.get('checkpoint') and (self.perceiver is not None):
                _xg = self._mv2_update(world, plan, int(step0), obs)
                if _xg is not None:
                    world = self.world = _xg
                    continue
            world = (yield from self._init_world(obs))
            self.world = world

    def _mv2_update(self, world, plan, step0: int, obs):
        import copy
        from .twin import safe_name
        _4g = self.perceiver
        _8g = getattr(_4g, 'side', None)
        _2g = plan.get('final_ck') or {}
        if _8g is None or _8g.ep != obs.get('episode_id') or (not _2g) or (not world.goals):
            return None
        done = _c(plan, step0, len(plan['actions']))
        done_n = {n for n, _s in done}
        moved, ignore = ({}, [])
        for n, _0g in plan.get('goals') or []:
            if n not in world.parts:
                continue
            f = _2g.get(safe_name(n))
            if f is None:
                return None
            old = np.asarray(world.parts[n].pos, float)
            if n in done_n or np.linalg.norm(f[0][:2] - old[:2]) > 0.004 or (not np.allclose(f[1], world.parts[n].rot, atol=0.2)):
                moved[n] = f
                ignore += [old[:2], np.asarray(f[0][:2])]
        if not moved:
            return None
        try:
            _1g = _8g.changes(obs, world.fixture, ignore, robot=self.robot)
        except Exception as exc:
            self.log(f'[mv2] side change check failed: {exc!r}')
            return None
        if _1g is None:
            self.log('[mv2] side views cannot judge the scene: wrist re-survey')
            return None
        if _1g:
            self.log(f'[mv2] side views see unexpected changes {_1g}: wrist re-survey')
            return None
        w = copy.copy(world)
        w.parts = {n: copy.deepcopy(p) for n, p in world.parts.items()}
        w.goals = list(world.goals)
        for n, _7g in done:
            if (n, _7g) in w.goals:
                w.goals.remove((n, _7g))
            w.parts.pop(n, None)
            self._placed.add((_7g, _d(n)))
        for n, (pos, rot) in moved.items():
            if n in done_n or n not in w.parts:
                continue
            p = w.parts[n]
            old = p.pos.copy()
            p.pos, p.rot = (np.asarray(pos, float).copy(), np.asarray(rot, float).copy())
            for k in ('on_edge', 'lean_fit'):
                p.extra.pop(k, None)
            if p.part_id.startswith('bolt'):
                p.extra['pose'] = 'lying' if abs(p.rot[2, 0]) < 0.5 else p.extra.get('pose')
            cache = getattr(_4g, '_rcache', None)
            if cache is not None:
                cache[1][:] = [e for e in cache[1] if np.linalg.norm(e[0][:2] - old[:2]) > 0.03]
            for _3g, _9g in list(getattr(_4g, 'goal_last', {}).items()):
                if np.linalg.norm(np.asarray(_9g)[:2] - old[:2]) < 0.01:
                    _4g.goal_last[_3g] = p.pos.copy()
            for _5g, _6g in getattr(_4g, 'registry', {}).items():
                if np.linalg.norm(_6g.pos[:2] - old[:2]) < 0.01:
                    _6g.pos = p.pos.copy()
        _8g.accept()
        self.log(f"[mv2] side views: scene as planned after '{plan.get('checkpoint')}': no wrist re-survey; placed {sorted(done_n)}, moved {[(n, np.round(m[0], 3).tolist()) for n, m in moved.items() if n not in done_n]}")
        return w

    def script(self, obs):
        if self.twin is not None:
            yield from self.twin_script(obs)
            return
        world = self.perceiver.initial(self, obs)
        if hasattr(world, '__next__'):
            world = (yield from world)
        self.world = world
        self.log(f'[agent] goals {world.goals}')
        for _ah, _bh in world.goals:
            part = world.parts[_ah]
            if hasattr(self.perceiver, 'refine'):
                part = (yield from self.perceiver.refine(self, part))
                world.parts[_ah] = part
            if _bh not in G.seats(world.fixture):
                self.log(f'[agent] goal seat {_bh} not supported yet')
                continue
            seat = G.seats(world.fixture)[_bh]
            ok = (yield from self.pick(part))
            if not ok:
                continue
            yield from self.place(part, seat)
        yield from self.retreat()

    def retreat(self):
        p, _ch = self.motion.pose()
        yield self.motion.line(p + np.array([0, 0, 0.08]), _ch, vmax=0.6, grip=1.0)

    def pick(self, part: G.PartState):
        k = G.KIT[part.part_id]
        if part.shape == 'bolt':
            axis = part.rot[:, 0]
            if axis[2] < -0.95:
                return (yield from self.pick_standing_bolt(part))
            if axis[2] < -0.3:
                return (yield from self.pick_leaning_bolt(part))
            s = 0.15 * (k['L'] + k['hh'])
            p = part.pos + axis * s
            width = k['d']
            _eh = np.array([axis[0], axis[1]])
            _eh /= np.linalg.norm(_eh) + 1e-09
            yaw = math.atan2(-_eh[0], _eh[1])
            _fh = TABLE_Z
        elif part.shape == 'nut':
            yaw = math.atan2(part.rot[1, 0], part.rot[0, 0])
            width = k['af']
            p = part.pos.copy()
            _fh = TABLE_Z
        else:
            yaw = 0.0
            width = k['od']
            p = part.pos.copy()
            _fh = TABLE_Z
        yaw = self.grip_yaw(yaw)
        _dh = topdown_R(yaw)
        _gh = min(1.0, GR.opening_for_gap(width + 0.035))
        site_z = _fh + GR.pad_bottom(width) + 0.003
        above = np.array([p[0], p[1], site_z + 0.12])
        try:
            yield self.motion.line(above, _dh, vmax=0.8, grip=_gh)
            yield self.motion.line(np.array([p[0], p[1], site_z]), _dh, vmax=0.3, grip=_gh)
        except IKError as exc:
            self.log(f'[agent] pick IK: {exc}')
            return False
        yield from self.settle()
        yield self.motion.hold(max(8, int(os.environ.get('RCP_REALCLOSE', '0') or 0)), grip=0.0)
        obs = (yield _b)
        g = obs['proprio']['gripper']
        if os.environ.get('RCP_REALGRIP', '0') == '1':
            g = GR.either_scale(g, 0.0, GR.opening_for_gap(width))
        self.log(f'[agent] grasp {part.name}: gripper {g:.3f} (expect gap {width * 1000:.0f} mm)')
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.15]), _dh, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=p, site_z=site_z, yaw=yaw)
        return True

    def pick_standing_bolt(self, part):
        k = G.KIT[part.part_id]
        _jh = k['L'] + k['hh']
        top = part.pos[2] + 0.5 * _jh
        width = k['d']
        yaw = self.grip_yaw(math.pi / 2)
        _hh = topdown_R(yaw)
        site_z = top - 0.025 + GR.depth_for_gap(width)
        p = part.pos
        _ih = GR.opening_for_gap(width + 0.04)
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.1]), _hh, vmax=0.8, grip=_ih)
        yield self.motion.line(np.array([p[0], p[1], site_z]), _hh, vmax=0.3, grip=_ih)
        yield from self.settle()
        yield self.motion.hold(max(8, int(os.environ.get('RCP_REALCLOSE', '0') or 0)), grip=0.0)
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.15]), _hh, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=p, site_z=site_z, yaw=yaw, standing=True)
        return True

    def pick_leaning_bolt(self, part):
        k = G.KIT[part.part_id]
        _nh = k['L'] + k['hh']
        a = part.rot[:, 0]
        down = min(0.045, 0.4 * _nh)
        g = part.pos + a * (-0.5 * _nh + down)
        width = k['d']
        _lh = np.array([a[0], a[1]])
        _lh /= np.linalg.norm(_lh) + 1e-09
        yaw = self.grip_yaw(math.atan2(-_lh[0], _lh[1]))
        _kh = topdown_R(yaw)
        site_z = g[2] + GR.depth_for_gap(width)
        _mh = GR.opening_for_gap(width + 0.04)
        yield self.motion.line(np.array([g[0], g[1], site_z + 0.1]), _kh, vmax=0.8, grip=_mh)
        yield self.motion.line(np.array([g[0], g[1], site_z]), _kh, vmax=0.3, grip=_mh)
        yield from self.settle()
        yield self.motion.hold(max(8, int(os.environ.get('RCP_REALCLOSE', '0') or 0)), grip=0.0)
        yield self.motion.line(np.array([g[0], g[1], site_z + 0.15]), _kh, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=g, site_z=site_z, yaw=yaw, standing=True)
        return True

    def place(self, part: G.PartState, seat: G.Seat):
        if seat.kind == 'tray':
            yield from self.place_tray(part, seat)
        else:
            self.log(f'[agent] place in {seat.kind} needs the twin: skipped (never seat blind)')
            yield self.motion.hold(2, grip=1.0)

    def place_tray(self, part, seat):
        h = self.held
        if part.shape == 'bolt' and (not h.get('standing')):
            yaw = self.grip_yaw(seat.yaw)
        else:
            yaw = h['yaw']
        _oh = topdown_R(yaw)
        c = seat.xy
        _ph = seat.top_z + 0.03 + (h['site_z'] - TABLE_Z)
        yield self.motion.line(np.array([c[0], c[1], _ph + 0.05]), _oh, vmax=0.8, grip=0.0)
        yield self.motion.line(np.array([c[0], c[1], _ph]), _oh, vmax=0.4, grip=0.0)
        yield from self.settle()
        yield self.motion.hold(max(6, int(os.environ.get('RCP_REALOPEN', '0') or 0)), grip=1.0)
        yield self.motion.line(np.array([c[0], c[1], _ph + 0.1]), _oh, vmax=0.6, grip=1.0)
