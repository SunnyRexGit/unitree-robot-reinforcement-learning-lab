"""Synchronous Gazebo + ROS 2 rollout environment. No MuJoCo transitions."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
from time import monotonic
from xml.etree import ElementTree as ET

import gymnasium as gym
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from go2_route_gz.msg import SimState
from policy import Controller
import yaml

PKG=Path(__file__).resolve().parents[1]
ROOT=PKG.parents[2]
CFG=yaml.safe_load((ROOT/"configs/training_gazebo.yaml").read_text())
DT=.02


def stamp(msg):
    t=msg.joints.header.stamp
    return t.sec*1000000000+t.nanosec


class Transport:
    def __init__(self, root):
        self.node=rclpy.create_node("exp010_trainer",namespace="/go2_sim")
        self.action=self.node.create_publisher(JointState,"targets",1)
        self.reset=self.node.create_publisher(Odometry,"training_reset",1)
        self.state=None
        self.node.create_subscription(SimState,"state",self.receive,1)
        scene=ET.parse(PKG/"worlds/route.sdf")
        scene.find("world/physics/real_time_factor").text="0"
        scene.write(root/"train.sdf",encoding="unicode")
        with (root/"server.log").open("a") as log:
            self.proc=subprocess.Popen(["gz","sim","-s","-r",str(root/"train.sdf")],
                start_new_session=True,env={**os.environ,"GO2_GZ_TRAIN":"1"},
                stdout=log,stderr=subprocess.STDOUT)

    def receive(self,msg):
        if self.state is None or stamp(msg)>stamp(self.state):
            self.state=msg

    def wait(self,previous=None):
        deadline=monotonic()+12
        while self.state is None or (previous is not None and stamp(self.state)<=previous):
            if self.proc.poll() is not None or monotonic()>deadline:
                raise RuntimeError("No Gazebo response, see server.log")
            rclpy.spin_once(self.node,timeout_sec=.05)
        if previous is not None and stamp(self.state)-previous!=20000000:
            raise RuntimeError("Gazebo policy tick skipped")
        return self.state

    def restart(self,x,y,z,yaw):
        state=self.wait()
        begin=monotonic()
        while not self.reset.get_subscription_count() or not self.action.get_subscription_count():
            if monotonic()-begin>5:
                raise RuntimeError("Training subscribers not discovered")
            rclpy.spin_once(self.node,timeout_sec=.01)
        reset=Odometry()
        reset.header.stamp=state.joints.header.stamp
        p=reset.pose.pose
        p.position.x,p.position.y,p.position.z=map(float,(x,y,z))
        p.orientation.w,p.orientation.z=math.cos(yaw/2),math.sin(yaw/2)
        self.reset.publish(reset)
        msg=self.wait(stamp(state))
        pos=msg.base.pose.pose.position
        if math.dist((x,y,z),(pos.x,pos.y,pos.z))>.012:
            raise RuntimeError(f"Gazebo reset failed, wanted {x,y,z}, got {pos}")
        return msg

    def step(self,target):
        s=self.state
        self.action.publish(JointState(header=s.joints.header,name=s.joints.name,position=target.tolist()))
        return self.wait(stamp(s))

    def close(self):
        self.node.destroy_node()
        if self.proc.poll() is None:
            os.killpg(self.proc.pid,signal.SIGINT)
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid,signal.SIGTERM)
                self.proc.wait(timeout=18)


class Balance:
    def __init__(self):
        self.side=0
        self.duration=0.
        self.unsteady=False
        self.recovered=False
        self.crest=False

    def score(self,roll,rate,support,x,tilt,valid):
        b=CFG["balance"]
        side={(True,False,True,False):1,(False,True,False,True):-1}.get(tuple(support),0)
        self.duration=(self.duration+DT if self.side==side else DT) if side else 0.
        self.side=side
        # Ignore short stance transitions. Recovery bonus is bounded per episode.
        if abs(roll)>math.radians(18):
            self.unsteady=True
        recovery=valid and self.unsteady and not self.recovered and abs(roll)<.12 and abs(rate)<.6
        self.recovered |= recovery
        crest=valid and not self.crest and 5.15<=x<=5.8 and tilt<math.radians(12) and abs(rate)<1.
        self.crest |= crest
        return (DT*(b["roll"]*roll**2+b["roll_rate"]*rate**2+
                    b["unilateral"]*(self.duration>b["grace_seconds"]))
                +b["recovery"]*recovery+b["crest"]*crest)


class GazeboEnv(gym.Env):
    def __init__(self,transport):
        self.io=transport
        self.ctrl=Controller(PKG/"policy")
        self.action_space=gym.spaces.Box(-1.,1.,(12,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-100.,100.,(53,),dtype=np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        c=self.ctrl
        kind=(options or {}).get("start")
        if kind is None:
            kind=self.np_random.choice(["full","ramp","stairs"],p=CFG["starts"])
        c.start=str(kind)
        c.reset()
        self.balance=Balance()
        self.balance.crest=kind=="stairs"
        self.k=0
        noise=self.np_random.uniform(-1,1,3) if (options or {}).get("randomize",True) else np.zeros(3)
        x={"full":0.,"ramp":1.4,"stairs":5.35}[kind]+noise[0]*.05
        self.peak=x
        self.height=c.height(x)
        self.rear_best=np.zeros((2,c.cfg["count"],3))
        msg=self.io.restart(x,noise[1]*.05,.30+self.height,noise[2]*.1)
        if list(msg.joints.name)!=c.cfg["order"]:
            raise ValueError("Joint order mismatch")
        self.obs=c.observe(msg,0.)
        if c.outcome or not np.isfinite(self.obs).all():
            raise RuntimeError(f"Invalid starting state: {c.outcome}")
        return self.obs,{"start":c.start}

    def step(self,action):
        c=self.ctrl
        action=np.clip(action,-1.,1.)
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite action")
        delta=action-c.prev
        before=c.highest.copy()
        stage=c.stage
        previous_speed=self.obs[30]/2
        c.prev=action
        msg=self.io.step(c.home+.25*action.astype(float))
        self.k+=1
        t=self.k*DT
        o=c.observe(msg,t)
        if not np.isfinite(o).all():
            raise FloatingPointError("Invalid simulation state")
        self.obs=o
        p=msg.base.pose.pose.position
        q=msg.base.pose.pose.orientation
        v=msg.base.twist.twist.linear
        a=msg.base.twist.twist.angular
        vx=v.x+2*((q.x*q.y-q.w*q.z)*v.y+(q.x*q.z+q.w*q.y)*v.z-(q.y*q.y+q.z*q.z)*v.x)
        vy=v.y+2*((q.x*q.y+q.w*q.z)*v.x+(q.y*q.z-q.w*q.x)*v.z-(q.x*q.x+q.z*q.z)*v.y)
        tilt=math.acos(np.clip(-float(o[5]),-1.,1.))
        roll=math.atan2(-o[4],-o[5])
        timeout=c.outcome in ("timeout","stalled")
        failed=c.outcome in ("outside_lane","base_height","tilt","forbidden_contact","joint_limit")
        valid=not failed and any(msg.support)
        bal=self.balance.score(roll,a.x,msg.support,p.x,tilt,valid)
        track=math.exp(-((vx-previous_speed)**2+vy**2)/.025)
        stable=math.exp(-((p.z-c.height(p.x)-.27)**2)/.0025)
        reward=bal+DT*(3*track+.3*(-o[5])+.3*stable-4*p.y**2-5*(1-math.cos(o[48]))
                       -.05*np.mean(delta**2)-.001*np.mean(np.square(msg.joints.velocity))
                       -.04*(a.x*a.x+a.y*a.y)-2*(t-c.progress_time>=1.))
        if valid:
            reward+=5*max(0.,p.x-self.peak)
            self.peak=max(self.peak,p.x)
            h=min(c.height(p.x),c.cfg["profile"][-1])
            reward+=40*max(0.,h-self.height)
            self.height=max(self.height,h)
            if c.stage>stage:
                reward+=c.cfg["route"]["milestones"][stage]
            gains=c.highest-before
            reward+=.5*sum(gains[:2])+1.5*sum(gains[2:])+5.5*(min(c.highest)-min(before))
            for j in (2,3):
                level=c.highest[j]
                if level>=24 or msg.support[j] or msg.riser[j]:
                    continue
                dx=msg.foot_x[j]-(6.+.30*level)
                lift=msg.foot_z[j]-c.cfg["profile"][-1]-.10*level
                if -.16<=dx<=.15 and lift>.005:
                    high=min(1.,lift/.11)
                    old=self.rear_best[j-2,level]
                    new=np.maximum(old,[high,high*min(1.,(dx+.16)/.182),float(dx>=.022 and lift>=.1)])
                    reward+=float((new-old)@[.8,.4,.8])
                    old[:]=new
        reward+=100*(c.outcome=="success")-10*failed-2*timeout
        info=dict(start=c.start,x=p.x,roll=math.degrees(roll),balance=float(bal),steps=int(min(c.highest)),
                  reason=c.outcome,is_success=c.outcome=="success")
        return o,float(reward),bool(c.outcome and not timeout),timeout,info


def snapshot(model,norm,folder):
    folder.mkdir(exist_ok=False)
    model.save(folder/"policy")
    norm.save(folder/"vecnormalize.pkl")
    weights={k:v.cpu().numpy() for k,v in model.policy.state_dict().items()
             if "policy_net" in k or "action_net" in k}
    np.savez(folder/"pending.npz",mean=norm.obs_rms.mean,std=np.sqrt(norm.obs_rms.var+norm.epsilon),
             clip=norm.clip_obs,**weights)
    with np.load(folder/"pending.npz") as weights_file:
        test=Controller(PKG/"policy")
        test.w=dict(weights_file)
        obs=norm.get_original_obs()[0]
        reference=model.predict(norm.normalize_obs(obs),deterministic=True)[0]
        np.testing.assert_allclose(test.actor(obs),reference,atol=1e-5)
    (folder/"pending.npz").replace(folder/"actor.npz")


def train(smoke):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    torch.set_num_threads(1)
    total=1000 if smoke else CFG["total_timesteps"]
    interval=1000 if smoke else CFG["checkpoint_interval"]
    opts=CFG["ppo"]
    assert total%interval==interval%opts["n_steps"]==0
    root=ROOT/"runs"/(CFG["task"]+("_smoke" if smoke else ""))
    root.mkdir(exist_ok=False)
    shutil.copy2(ROOT/"configs/training_gazebo.yaml",root)
    shutil.copy2(Path(__file__),root)
    ck=ROOT/CFG["initial_checkpoint"]
    print(f"Exp010 Gazebo | {total} 步 | 每 {interval} 步保存 | {ck}",flush=True)
    rclpy.init()
    io=Transport(root)
    try:
        env=GazeboEnv(io)
        norm=VecNormalize.load(ck/"vecnormalize.pkl",DummyVecEnv([lambda:env]))
        norm.training=norm.norm_reward=True
        norm.gamma=opts["gamma"]
        model=PPO.load(ck/"policy.zip",env=norm,seed=CFG["seed"],tensorboard_log=str(root/"tb"),**opts)
        assert model.observation_space.shape==(53,) and model.policy.optimizer.state
        if smoke:
            for start in ("full","stairs","ramp","full"):
                o,_=env.reset(options={"start":start,"randomize":False})
                print("Reset",start,io.state.base.pose.pose.position,flush=True)
                for _ in range(60):
                    o,r,d,tr,info=env.step(np.zeros(12))
                    assert not d and not tr and np.isfinite(r),info
                assert o[49:].all(),o
            o,_=env.reset(options={"start":"full","randomize":False})
            for i in range(150):
                o,_,d,tr,info=env.step(model.predict(norm.normalize_obs(o),deterministic=True)[0])
                if d or tr:
                    break
            print("Deterministic reset gait",info,flush=True)
            assert info["x"]>.35 and not (d or tr), info
        print("PPO 与归一化已恢复，开始 Gazebo 训练",flush=True)
        began=monotonic()
        results=Counter()
        samples=[]
        class Report(BaseCallback):
            def _on_step(self):
                info=self.locals["infos"][0]
                if info["reason"]:
                    results[info["reason"]]+=1
                samples.append((abs(info["roll"]),info["balance"]))
                n=self.num_timesteps
                if n%250==0:
                    rate=n/(monotonic()-began)
                    roll,balance=np.mean(samples,axis=0)
                    print(f"{n:6}/{total} {n/total:6.2%} | {rate:.0f} 步/s | {info['start']} "
                          f"x={info['x']:.2f} m 阶={info['steps']} | 平均横滚 {roll:.1f}° "
                          f"平衡项 {balance:+.4f} | 剩余 {(total-n)/60/rate:.1f} 分钟 | {dict(results)}",flush=True)
                    samples.clear()
                return True
        previous=model.policy.action_net.weight.detach().clone()
        for end in range(interval,total+1,interval):
            model.learn(interval,callback=Report(),reset_num_timesteps=(end==interval),tb_log_name="Gazebo")
            assert model.num_timesteps==end
            change=float(torch.max(torch.abs(model.policy.action_net.weight.detach()-previous)))
            if not np.isfinite(change) or change==0:
                raise RuntimeError("PPO did not update its actor")
            snapshot(model,norm,root/f"{end:07d}")
            print(f"已保存 {end} 步，动作层最大变化 {change:.6g}",flush=True)
            previous=model.policy.action_net.weight.detach().clone()
        print(f"完成 Gazebo 训练 {total} 步",flush=True)
    finally:
        io.close()
        rclpy.try_shutdown()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    train(parser.parse_args().smoke)
