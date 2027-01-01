"""Stair-only training environment. Last four inputs are load-bearing feet."""
from gymnasium import spaces
import mujoco
import numpy as np

from go2_rl.envs.course import CourseEnv
from go2_rl.mdp.rewards import slope_reward
from go2_rl.terrains.generator import stair_course
from go2_rl.utils.config import finite_float, load_config


class StairEnv(CourseEnv):
    stair_base_z = 0.

    def __init__(self, level=0, render_mode=None):
        self.cfg = load_config("configs/training_stairs.yaml")
        self.level = level
        super().__init__("stairs", trot_config=self.cfg["trot"], render_mode=render_mode)
        self.action_scale.fill(finite_float(self.cfg["action_scale"], "action_scale", minimum=1e-6))
        self.max_episode_steps = round(self.cfg["episode_seconds"]/self.control_dt)
        self.trot["clearance_m"] = self.course.rise + .03
        self.command_target_scaled = self.trot["command"][0]*self.scales["velocity_commands"][0]
        self.reward_settings["world_xy_tracking"] = True
        self.observation_space = spaces.Box(-self.observation_clip, self.observation_clip,
                                            shape=(53,), dtype=np.float32)
        self.step_ids = {self.model.geom(f"step_{j}").id: j for j in range(1,self.course.count+1)}

    def _load_scene(self):
        self.course = stair_course(self.level)
        super()._load_scene()

    def set_level(self, level):
        if level != self.level:
            rng = self.np_random
            self.close()
            self.__init__(level, self.render_mode)
            self.np_random = rng

    def _contacts(self):
        _, slip = super()._contacts()
        self.treads = np.full(4, -1, dtype=int)
        self.hits = np.zeros(4, dtype=bool)
        self.loads = np.zeros(4)
        force = np.zeros(6)
        for j,c in enumerate(self.data.contact):
            a,b = int(c.geom1),int(c.geom2)
            if self.model.geom_bodyid[a] != 0:
                a,b = b,a
            if self.model.geom_bodyid[a] != 0 or b not in self.foot_index:
                continue
            mujoco.mj_contactForce(self.model,self.data,j,force)
            if force[0] <= self.termination_settings["contact_force_threshold_n"]:
                continue
            idx = self.foot_index[b]
            if abs(c.frame[2]) >= .85:
                self.loads[idx] += force[0] * abs(c.frame[2])
                self.treads[idx] = max(self.treads[idx], self.step_ids.get(a,0))
            elif a in self.step_ids:
                self.hits[idx] = True
        return self.treads >= 0, slip

    def _augment(self, obs, info):
        y, yaw = info["base_position"][1], self._heading_error()
        info.update(lateral_error_m=float(y), heading_error_rad=yaw,
                    world_velocity=self.data.xmat[self.base_id].reshape(3,3) @ info["base_linear_velocity"],
                    level=self.level, rise_cm=round(self.course.rise*100), steps=self.course.count,
                    best_height_m=self.best_height, completed_steps=int(self.complete))
        return np.concatenate((obs, np.array([y, yaw, *info["contacts"]], dtype=np.float32)))

    def reset(self, *, seed=None, options=None):
        obs,info = super().reset(seed=seed,options=options)
        info["contacts"], _ = self._contacts()
        self.prev_hits = self.hits.copy()
        self.rear_best = np.zeros((2, self.course.count, 4))
        self.support_samples = np.zeros(2, dtype=int)
        self.last_support = np.full(2, -1)
        self.rear_peak = np.zeros(2)
        self.rear_crossed = np.zeros(2, dtype=int)
        self.weight_n = -self.model.body_subtreemass[0] * self.model.opt.gravity[2]
        self.highest = np.zeros(4, dtype=int)
        self.complete = 0
        self.best_height = 0.
        self.last_x = self.progress_x = info["base_position"][0]
        self.progress_step = 0
        return self._augment(obs,info),info

    def _rear_progress(self, failed):
        """Pay each swing milestone at most once per foot and target tread."""
        delta = np.zeros(4)
        landed = 0
        if not failed:
            for i, g in enumerate(self.feet[2:]):
                j = i + 2
                origin = self.highest[j]
                if origin >= self.course.count:
                    continue
                edge = self.course.start + origin * self.course.tread
                x, _, z = self.data.geom_xpos[g]
                radius = self.model.geom_size[g, 0]
                support = self.treads[j]
                stable = support > origin and not self.hits[j] and x >= edge + radius
                if stable:
                    self.support_samples[i] = (self.support_samples[i] + 1
                                               if self.last_support[i] == support else 1)
                    self.last_support[i] = support
                    if self.support_samples[i] >= self.cfg["stairs"]["stable_samples"]:
                        self.highest[j] = support
                        landed += 1
                        self.support_samples[i] = 0
                    continue
                self.support_samples[i] = 0
                if support >= 0 or self.hits[j] or not edge-.16 <= x <= edge+.15:
                    continue
                lift = max(0., z - radius - self.stair_base_z - origin*self.course.rise)
                self.rear_peak[i] = max(self.rear_peak[i], lift)
                # Other feet must carry weight; flight alone cannot earn swing points.
                if self.loads.sum() < .45*self.weight_n or lift < .005:
                    continue
                high = min(1., lift / (self.course.rise+.01))
                advance = min(1., (x-edge+.16)/(.16+radius)) * high
                crossed = x >= edge+radius and lift >= self.course.rise
                best = self.rear_best[i, origin]
                if crossed and not best[3]:
                    self.rear_crossed[i] += 1
                new = np.maximum(best, [1., high, advance, float(crossed)])
                delta += new - best
                best[:] = new
        return dict(rear_unload=float(delta[0]), rear_lift=float(delta[1]),
                    rear_advance=float(delta[2]), rear_cross=float(delta[3]), rear_step=landed)

    def step(self, action):
        obs,_,done,timeout,info = super().step(action)
        x,y,_ = info["base_position"]
        success = info["is_success"]
        failed = done and not success
        weighted, raw = info["reward_terms"], info["raw_reward_terms"]
        rear_events = self._rear_progress(failed)
        info.update(rear_peak_lift_m=self.rear_peak.tolist(),
                    rear_crossings=self.rear_crossed.tolist(),
                    rear_stable_treads=self.highest[2:].tolist())
        # Replace the generic course bonus with a single stair event.
        weighted.pop("course",None)
        raw.pop("course",None)
        cfg = self.cfg["stairs"]
        previous = self.highest[:2].copy()
        if not failed:
            self.highest[:2] = np.maximum(previous, self.treads[:2])
        gained = self.highest[:2] - previous
        completed = int(self.highest.min())
        # All four feet must have supported on or above each newly cleared tread.
        if x >= self.progress_x + .02 or rear_events["rear_step"]:
            self.progress_x, self.progress_step = max(x,self.progress_x), self.elapsed_steps
        idle = (self.elapsed_steps-self.progress_step)*self.control_dt
        if idle >= cfg["stall_seconds"] and not done:
            timeout = self._needs_reset = True
            info["termination_reasons"].append("stalled")
        self.best_height, terms, values = slope_reward(
            cfg, elevation=completed*self.course.rise, best=self.best_height, dx=x-self.last_x,
            y=y, yaw=self._heading_error(), supported=info["contacts"].any(), failed=failed,
            outside="outside_lane" in info["termination_reasons"] and not raw["termination_penalty"],
            success=success, timeout=timeout, dt=self.control_dt)
        events = dict(front_step=float(gained.mean()), **rear_events,
                      completed_step=completed-self.complete,
                      riser_hit=int(np.count_nonzero(self.hits & ~self.prev_hits)),
                      stalled=float(idle >= 1.))
        raw.update(values, **events)
        weighted.update(terms)
        for key,value in events.items():
            weighted[key] = cfg[key]*value*(self.control_dt if key=="stalled" else 1.)
        self.last_x, self.prev_hits, self.complete = x, self.hits.copy(), completed
        return self._augment(obs,info),sum(weighted.values()),done,timeout,info
