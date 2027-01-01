"""Continuous route with a single success gate and optional practice starts."""
import numpy as np
from go2_rl.envs.course import CourseEnv
from go2_rl.envs.stairs import StairEnv
from go2_rl.terrains.route import Route
from go2_rl.utils.config import load_config


class RouteEnv(StairEnv):
    route_camera = True

    def __init__(self, render_mode=None, training=False):
        self.settings = load_config("configs/training_route.yaml")
        self.route = self.settings["route"]
        self.training = training
        self.phase_id = 0
        self.samples = 0
        super().__init__(self.route["step_level"],render_mode)
        self.stair_base_z = self.course.base_z
        self.cfg["stairs"].update(self.settings["stairs"])
        self.reward_settings["weights"].update(self.settings["weights"])
        self.max_episode_steps = round(self.settings["episode_seconds"]/self.control_dt)
        self.boundaries = [self.course.ramp.start, self.course.ramp.crest,
                           self.course.start, self.course.crest+.38]

    def _load_scene(self):
        self.course = Route()
        CourseEnv._load_scene(self)

    def _targets(self, x, obs, info):
        # Interpolate within 20 cm of transitions. Do not stop short of the last riser.
        index = sum(x >= b+.2 for b in self.boundaries)
        blend = 0. if index == 4 else max(0.,(x-self.boundaries[index]+.2)/.4)
        if index == 3 and self.complete < self.course.count:
            blend = 0.
        def interp(values):
            return values[index]*(1-blend) + values[min(index+1,4)]*blend
        self.command[0] = interp(self.route["speeds"])
        obs[30] = self.command[0]*self.scales["velocity_commands"][0]
        info["command"] = self.command.astype(np.float32)
        for name in ("trot","clearance"):
            self.trot["weights"][name] = interp(self.route[name])
        self.trot["clearance_m"] = interp([.04,.05,.04,self.course.rise+.03,.04])
        info.update(start_kind=self.start_kind, milestone=self.stage, terrain="route")
        return obs

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        start = options.pop("start_kind",None)
        if start is None:
            start = int(self.np_random.choice(3,p=self.settings["starts"][self.phase_id])) if self.training else 0
        if start not in (0,1,2) or "spawn_xy" in options:
            raise ValueError("Use start_kind 0, 1 or 2")
        self.start_kind = start
        self.stage = start
        offsets = (0., self.course.ramp.start-.6, self.course.start-.65)
        noise = self.reset_noise["position_xy_m"] if options.get("randomize",True) else 0.
        xy = self.np_random.uniform(-noise,noise,2)
        xy[0] += offsets[start]
        options["spawn_xy"] = xy
        elevation = self.course.elevation(*xy)
        original = self.initial_height
        try:
            self.initial_height = original + elevation
            obs,info = super().reset(options=options)
        finally:
            self.initial_height = original
        self.peak_x = float(xy[0])
        self.ramp_peak = self.last_ramp = elevation
        self.standing = 0
        return self._targets(self.peak_x,obs,info), info

    def _milestones(self, x, supported, failed):
        gates = [x >= self.course.ramp.start, x >= self.course.ramp.crest+.2,
                 x >= self.course.start, self.complete == self.course.count]
        if self.stage < 4 and supported and not failed and gates[self.stage]:
            self.stage += 1
            return self.route["milestones"][self.stage-1]
        return 0.

    def step(self, action):
        obs,_,failed,timeout,info = super().step(action)
        raw, terms = info["raw_reward_terms"], info["reward_terms"]
        x,y,_ = info["base_position"]
        support = bool(info["contacts"].any())
        if not failed and support:
            self.ramp_peak = max(self.ramp_peak, min(self.course.base_z,self.ground_height(x,y)))
        # StairEnv already pays for supported stair elevation, independently of ramp height.
        raw["ramp_gain"] = self.ramp_peak - self.last_ramp
        self.last_ramp = self.ramp_peak
        terms["ramp_gain"] = raw["ramp_gain"] * self.route["ramp_gain"]
        raw["forward_progress"] = max(0.,x-self.peak_x) if support and not failed else 0.
        self.peak_x += raw["forward_progress"]
        terms["forward_progress"] = raw["forward_progress"] * self.cfg["stairs"]["forward_progress"]
        raw["milestone"] = terms["milestone"] = self._milestones(x,support,failed)
        feet = self.data.geom_xpos[self.feet,0]
        stable = (not failed and self.stage == 4 and self.treads.min() == self.course.count
                  and feet.min() >= self.course.crest and feet.max() <= self.course.end
                  and info["tilt_deg"] < 20 and np.linalg.norm(info["world_velocity"]) < self.route["max_stand_speed"])
        self.standing = self.standing+1 if stable else 0
        finished = self.standing >= self.required_steps
        success = finished and self.start_kind == 0
        if finished:
            timeout = False
            self._needs_reset = True
            raw["timeout"] = terms["timeout"] = 0.
        if self.training:
            # Workers step in lockstep, so local counters give the exact global phase.
            self.samples += self.settings["parallel_environments"]
            phase = min(2,self.samples // self.settings["phase_steps"])
            if phase != self.phase_id:
                self.phase_id = phase
                if not failed and not finished:
                    timeout = self._needs_reset = True  # bootstrap at the curriculum boundary
        raw["finish"] = float(success)
        terms["finish"] = self.route["finish"] * raw["finish"]
        info.update(is_success=success, practice_finished=finished and not success,
                    hold_steps=self.standing, best_height_m=self.ramp_peak+self.best_height,
                    peak_x_m=self.peak_x)
        return self._targets(x,obs,info),sum(terms.values()),failed or finished,timeout,info
