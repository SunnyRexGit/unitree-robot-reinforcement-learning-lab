#!/usr/bin/python3
"""ROS 2 policy for the Gazebo-only continuous course."""
import json
import math
import numpy as np


class Controller:
    def __init__(self, folder, start="full"):
        self.start=start
        self.cfg=json.loads((folder/"spec.json").read_text())
        with np.load(folder/"actor.npz") as data:
            self.w=dict(data)
        self.home=np.array(self.cfg["nominal"])
        self.reset()

    def reset(self):
        self.prev=np.zeros(12)
        self.highest=np.zeros(4,dtype=int)
        self.support_ticks=np.zeros(4,dtype=int)
        self.last=np.zeros(4,dtype=int)
        self.stage={"full":0,"ramp":1,"stairs":2}[self.start]
        self.hold=0
        self.progress=self.progress_time=0.
        self.outcome=""

    def actor(self,obs):
        w=self.w
        x=np.clip((obs.astype(np.float32)-w["mean"])/w["std"],-w["clip"],w["clip"]).astype(np.float32)
        for layer in ["mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net"]:
            x=w[layer+".weight"]@x+w[layer+".bias"]
            if layer!="action_net":
                x=np.tanh(x)
        return np.clip(x,-1,1)

    def tread(self,x):
        c=self.cfg
        if x<c["stairs"] or x>c["end"]:
            return 0
        return min(c["count"],1+int((x-c["stairs"]+1e-9)/c["tread"]))

    def height(self,x):
        c=self.cfg
        u=(x-c["ramp_start"])/c["dx"]
        return float(np.interp(u,np.arange(len(c["profile"])),c["profile"]))+c["rise"]*self.tread(x)

    def speed(self,x):
        c=self.cfg
        bounds=[c["ramp_start"],c["ramp_start"]+c["dx"]*(len(c["profile"])-1),c["stairs"],c["crest"]+.38]
        i=sum(x>=b+.2 for b in bounds)
        speeds=c["route"]["speeds"]
        if i==4:
            return speeds[4]
        a=max(0.,(x-bounds[i]+.2)/.4)
        if i==3 and self.highest.min()<c["count"]:
            a=0.
        return (1-a)*speeds[i]+a*speeds[i+1]

    def observe(self,msg,t):
        c=self.cfg
        pose=msg.base.pose.pose
        p,q=pose.position,pose.orientation
        a=msg.base.twist.twist.angular
        v=msg.base.twist.twist.linear
        gravity=[2*(q.w*q.y-q.x*q.z),-2*(q.y*q.z+q.w*q.x),2*(q.x*q.x+q.y*q.y)-1]
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        support=np.asarray(msg.support,dtype=bool)
        xfeet=np.asarray(msg.foot_x)
        tread=np.array([self.tread(x) if on else -1 for x,on in zip(xfeet,support)])
        before=self.highest.copy()
        self.highest[:2]=np.maximum(self.highest[:2],tread[:2])
        for i in (2,3):
            edge=c["stairs"]+self.highest[i]*c["tread"]
            if tread[i]>self.highest[i] and not msg.riser[i] and xfeet[i]>=edge+.022:
                self.support_ticks[i]=self.support_ticks[i]+1 if self.last[i]==tread[i] else 1
                if self.support_ticks[i]>=3:
                    self.highest[i]=tread[i]
            else:
                self.support_ticks[i]=0
        self.last=tread
        if p.x>=self.progress+.02 or np.any(self.highest[2:]>before[2:]):
            self.progress=max(p.x,self.progress)
            self.progress_time=t
        gates=[p.x>=c["ramp_start"],p.x>=c["ramp_start"]+c["dx"]*(len(c["profile"])-1)+.2,
               p.x>=c["stairs"],self.highest.min()==c["count"]]
        if self.stage<4 and support.any() and gates[self.stage]:
            self.stage+=1
        stable=(self.stage==4 and tread.min()==c["count"] and xfeet.min()>=c["crest"]
                and xfeet.max()<=c["end"] and -gravity[2]>math.cos(math.radians(20))
                and math.hypot(v.x,v.y,v.z)<c["route"]["max_stand_speed"])
        self.hold=self.hold+1 if stable else 0
        positions=np.asarray(msg.joints.position)
        limits=np.asarray(c["limits"])
        if not self.outcome:
            if abs(p.y)>c["lane"]:
                self.outcome="outside_lane"
            elif not .15<=p.z-self.height(p.x)<=.65:
                self.outcome="base_height"
            elif -gravity[2]<math.cos(math.pi/4):
                self.outcome="tilt"
            elif msg.body_contact:
                self.outcome="forbidden_contact"
            elif np.any((positions<limits[:,0]-.05)|(positions>limits[:,1]+.05)):
                self.outcome="joint_limit"
            elif self.hold>=50:
                self.outcome="success" if self.start=="full" else "practice_finished"
            elif t-self.progress_time>=5:
                self.outcome="stalled"
            elif t>=120:
                self.outcome="timeout"
        phase=math.tau*((2*t)%1)
        obs=np.concatenate(([a.x*.25,a.y*.25,a.z*.25],gravity,positions-self.home,
                            np.asarray(msg.joints.velocity)*.05,[self.speed(p.x)*2,0,0],
                            self.prev,[math.sin(phase),math.cos(phase),p.y,yaw],support)).astype(np.float32)
        if not np.isfinite(obs).all():
            self.outcome="invalid_state"
        return np.clip(obs,-100,100)

    def step(self,msg,t):
        obs=self.observe(msg,t)
        self.prev=self.actor(obs) if not self.outcome else np.zeros(12)
        return self.home+.25*self.prev
