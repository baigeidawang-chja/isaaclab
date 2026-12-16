"""4F-0 simulator. Only the sensor window crosses into the policy."""
import gymnasium as gym
import numpy as np
import torch

from .coordination_env import CoordinationEnv
from .coordination import boundary, stack
from .critical_passage import demand
from .patrol import CONTROL, DT, SUB, command, navigation
from .risk_stop import HISTORY, WIDTH, Interrupt, sensors


class Recorder:
    def __init__(self, env):
        self.env = env
        self.yaw = []
        self.tiles = []
        if env.evaluation:
            paths = [env.contacts.sensor_paths[i] for i in env.cids]
            filters = [[p.split("/Cobra/")[0]+"/ground/"+a for a in ("approach","strip","exit")] for p in paths]
            self.view = env.sim.physics_sim_view.create_rigid_contact_view(
                paths, filters, max_contact_data_count=32*len(paths))
            self.ids = [list(self.view.sensor_paths).index(p) for p in paths]
            assert self.view.filter_count == 3 and len(set(self.ids)) == len(paths)
            self.mapping = dict(paths=paths, filters=filters, ids=self.ids)

    def capture(self):
        self.yaw.append(self.env.robot.data.root_ang_vel_b[:, 2].clone())
        if self.env.evaluation:
            self.tiles.append(self.view.get_contact_force_matrix(DT)[:, :, 2].clone())

    def flush(self, name):
        z = torch.stack(self.tiles).cpu().numpy()[:, self.ids, :].reshape(len(self.tiles), -1, 4, 3)
        np.save(self.env.output/f"tiles_{name}.npy", z)
        self.tiles.clear()


class RiskEnv(CoordinationEnv):
    def __init__(self, cases, data_root, output, evaluation):
        super().__init__(cases, data_root, output, evaluation)
        n = self.num_envs
        methods = [b for b, m in cases]
        self.gate = Interrupt(methods)
        self.direct = np.isin(methods, ("B0", "H0"))
        self.danger = np.array([m == "O070" for b, m in cases])
        self.extend = np.isin(methods, ("H", "S", "H-Z", "H0")) & evaluation
        self.fixed = np.array([int(b[1:]) if b.startswith("G") else 9999 for b in methods])
        self.frames = np.zeros((n, HISTORY, WIDTH), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(HISTORY*WIDTH,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.point_recorder = Recorder(self)
        self.first_zero = np.full(n, -1)
        self.entered = np.zeros((n, 2), bool)
        self.cap = np.full(n, 1500)
        self.yaw_settle = []

    def reset_idx(self, indices):
        super().reset_idx(indices)
        self.first_zero[indices] = -1
        self.entered[indices] = False
        self.cap[indices] = 1500
        self.gate.reset(indices)

    def _advance(self, desired):
        super()._advance(desired)
        self.yaw = torch.stack(self.point_recorder.yaw).cpu().numpy()
        self.point_recorder.yaw.clear()
        assert self.yaw.shape == (SUB, self.num_envs) and np.isfinite(self.yaw).all()
        if len(self.yaw_settle) < 20:
            self.yaw_settle.append(self.yaw)

    def _observe(self):
        self.ref = demand(self.tick, "B1", 149)
        self.pos = self._position()
        self.error = self.goal - (self.pos-self.origin)
        self.raw_nav, self.nav = navigation(self.ref, self.error)
        self.drive = np.where(self.direct, self.ref, self.nav)
        imu = self.scene["imu"].data
        self.imu = torch.stack((imu.lin_acc_b[:, 0], imu.ang_vel_b[:, 2]), 1).cpu().numpy()
        # Finished evaluation slots have no receiver updates. Training still needs terminal observations.
        live = self.tick >= 0
        if self.evaluation:
            live &= ~self.done
        rows = np.zeros((self.num_envs, WIDTH), np.float32)
        for i in np.flatnonzero(live):
            rows[i] = sensors(self.imu[i], self.receiver[i].row, self.tick[i]*CONTROL)
        self.frames = stack(self.frames, rows, live)
        return torch.tensor(self.frames.reshape(self.num_envs, -1), device=self.device)

    def advance(self, decisions):
        t = self.tick.copy()
        active = (t >= 0) & ~self.done
        moving = active & (self.ref > 0)
        applied = self.gate.decide(decisions, moving, self.frames[:, -1] if self.evaluation else None,
                                   float(t[0])*CONTROL)
        applied |= moving & (t >= self.fixed)
        velocity = np.where(active & ~applied, self.drive, 0.)
        self.sent[:] = command(velocity, self.radius)[:, None]
        first = applied & (self.first_zero < 0)
        self.first_zero[first] = t[first]
        before = self.last_raw[-1].copy()
        self._advance(self.sent)
        raw = self.last_raw
        wheels = raw[:, :, 3:7]
        both = self.entered.copy()
        self.entered |= (wheels.max(0).reshape(-1, 2, 2).max(2) >= .30)
        # Geometry is for the observation horizon and offline reward only, never for granting a stop.
        braking = first & self.danger
        self.cap[braking] = np.maximum(189, t[braking]+120)
        long = braking & self.extend & both[:, 0] & ~both[:, 1]
        self.cap[long] = t[long]+600
        self.tick += 1
        self.goal += self.ref*CONTROL*active
        pos = self._position()
        self.origin[self.tick == 0] = pos[self.tick == 0]
        ids = t[None, :]*SUB + np.arange(1, SUB+1)[:, None]
        hit = np.where((wheels >= 2.30).all(2), ids, np.inf).min(0)
        new = np.isinf(self.exit_tick) & np.isfinite(hit) & active
        self.exit_tick[new] = hit[new]
        exit_limit = np.maximum(60000, self.exit_tick+4000)
        normal = ~(self.danger & (self.first_zero >= 0))
        limit = np.minimum(self.cap*SUB, np.where(normal, exit_limit, np.inf))
        edge = boundary(raw)
        if (edge.any(0) & (t < 0)).any():
            raise ValueError("Boundary during settling")
        lost = (edge & (ids <= limit)).any(0) & active
        term = active & (lost | (normal & (self.tick*SUB >= exit_limit)))
        trunc = active & ~term & (self.tick >= self.cap)
        self.done |= term | trunc
        for i in np.flatnonzero(active):
            self.receiver[i].update(t[i], raw[:, i, 11:15], raw[:, i, 35:39])
        z = dict(tick=t, active=active, moving=moving, raw_before=before, entered_before=both,
                 ref=self.ref, applied=applied, first=first, velocity=velocity, sent=self.sent.copy(),
                 dx=pos-self.pos, pos=pos, lost=lost, term=term, trunc=trunc, exit=new & ~lost)
        obs = self._observe()
        if not self.evaluation and self.done.any():
            idx = np.flatnonzero(self.done)
            z["final"] = obs.clone()
            self.reset_idx(idx)
            self.pos[idx] = self._position()[idx]
            self.origin[idx] = self.pos[idx]
            for field in (self.ref, self.nav, self.raw_nav, self.drive, self.error):
                field[idx] = 0.
            obs[idx] = 0.
        return obs, z
