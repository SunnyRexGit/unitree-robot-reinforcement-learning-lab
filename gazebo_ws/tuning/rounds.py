"""Feedback-driven 100k PPO rounds, with independent from-start Gazebo tests."""
import os, sys, json, time, shutil, math, subprocess, signal, argparse
from pathlib import Path
import numpy as np
import rclpy
from train_gz import Transport, GazeboEnv, ROOT, PKG, CFG, snapshot, stamp
from policy import Controller

def domain(i):
    os.environ.update(ROS_DOMAIN_ID=str(84+i),GZ_PARTITION=f'exp_route_{84+i}')

def record(line):
    print(line,flush=True)
    with (ROOT/'runs'/'rounds.log').open('a',encoding='utf-8') as f:
        f.write('\n'+line+'\n')

class RoutePolicy(Controller):
    def __init__(self,params):
        self.params=params
        super().__init__(PKG/'policy')

    def reset(self):
        super().reset()
        self.braking=0

    def speed(self,x):
        # Move the original 40 cm command transition back from the first riser.
        if self.params and 5.0<=x<6.2:
            alpha=np.clip((x-self.params['entry'])/.4,0.,1.)
            return .25+alpha*(self.params['speed']-.25) if x<6. else .2+(self.params['speed']-.2)*max(0.,(6.2-x)/.2)
        return super().speed(x)

    def observe(self,msg,t):
        obs=super().observe(msg,t)
        if self.params and self.stage==4:
            if self.braking or (min(msg.foot_x)>self.cfg['crest']+.045 and msg.base.pose.pose.position.x>self.cfg['crest']+.32):
                self.braking+=1
        return obs

    def apply(self,action):
        # Brake only after ALL four feet have reached tread 24. No pose/velocity resets.
        k=max(0.,1.-self.braking/self.params['brake']) if self.braking else 1.
        return np.clip(action,-1.,1.)*k

    def step(self,msg,t):
        obs=self.observe(msg,t)
        self.prev=self.apply(self.actor(obs)) if not self.outcome else np.zeros(12)
        return self.home+.25*self.prev

class Worker(GazeboEnv):
    def __init__(self,root,index,params):
        domain(index)
        rclpy.init()
        folder=root/f"server{index}"
        folder.mkdir(exist_ok=True)
        super().__init__(Transport(folder))
        self.ctrl=RoutePolicy(params)
        self.params=params
        self.index=index
        self.total=0

    def reset(self,*,seed=None,options=None):
        if self.params and options is None:
            if seed is not None: self.np_random=np.random.default_rng(seed)
            kind=self.np_random.choice(['full','ramp','stairs'],p=self.params['starts'])
            options={'start':kind}
            seed=None
        self.front_peak=np.zeros(2)
        return super().reset(seed=seed,options=options)

    def step(self,action):
        c=self.ctrl
        before=c.highest.copy()
        o,r,d,tr,info=super().step(c.apply(action))
        self.total+=1
        if self.params and info['reason'] in ('','success','practice_finished'):
            p=self.params
            msg=self.io.state
            x=info['x']
            r-=.02*p['center']*(msg.base.pose.pose.position.y**2+.35*(1-math.cos(o[48])))
            if x>=5.2:
                r+=p['first']*np.sum((before==0)&(c.highest>0))
                if any(msg.support):
                    for j in range(2):
                        if before[j] or msg.support[j] or msg.riser[j] or not 5.81<msg.foot_x[j]<6.14: continue
                        lift=np.clip((msg.foot_z[j]-c.cfg['profile'][-1])/.12,0,1)
                        advance=np.clip((msg.foot_x[j]-5.81)/.23,0,1)
                        value=lift*(.4+.6*advance)
                        r+=p['lift']*max(0.,value-self.front_peak[j])
                        self.front_peak[j]=max(self.front_peak[j],value)
        return o,float(r),d,tr,info

    def close(self):
        self.io.close()
        rclpy.try_shutdown()

def make(root,i,p):
    return Worker(root,i,p)

def probe():
    root=ROOT/'runs/gz_runtime/probe'
    root.mkdir(exist_ok=True)
    env=Worker(root,14,{})
    try:
        obs,_=env.reset(options={'start':'full','randomize':False})
        for i in range(300):
            obs,_,d,tr,info=env.step(env.ctrl.actor(obs))
            if (i+1)%100==0:print(info)
            if d or tr:break
    finally:env.close()

if __name__=='__main__' and sys.argv[1]=='probe':
    probe()
    sys.exit()

def train(root,previous,params):
    from functools import partial
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize,SubprocVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1)
    workers=SubprocVecEnv([partial(make,root,i,params) for i in range(8)],start_method="fork")
    counts={}
    best=0
    try:
        norm=VecNormalize.load(previous/'vecnormalize.pkl',workers)
        norm.training=norm.norm_reward=True
        opts={**CFG['ppo'],'n_steps':500,'learning_rate':params['lr'],'ent_coef':params['entropy']}
        model=PPO.load(previous/'policy.zip',env=norm,tensorboard_log=str(root/'tb'),seed=params['seed'],**opts)
        start=time.monotonic()
        class Report(BaseCallback):
            def _on_step(self):
                nonlocal best
                for info in self.locals['infos']:
                    best=max(best,info['steps'])
                    if info['reason']:
                        key=info['reason']
                        counts[key]=counts.get(key,0)+1
                        with (root/'episodes.jsonl').open('a') as f:
                            print(json.dumps(dict(n=self.num_timesteps,**{k:info[k] for k in ('x','start','steps','reason')})),file=f)
                if self.num_timesteps%1000==0:
                    print(f"{root.name} {self.num_timesteps}/100000 {self.num_timesteps/(time.monotonic()-start):.0f} 步/s 最高 {best} 级 {counts}",flush=True)
                return True
        for n in range(4000,100001,4000):
            model.learn(4000,callback=Report(),reset_num_timesteps=(n==4000))
            assert model.num_timesteps==n
            snapshot(model,norm,root/f'{n:07d}')
            np.save(root/f'{n:07d}'/'std.npy',model.policy.log_std.detach().cpu().exp().numpy())
        assert sum(workers.get_attr("total"))==100000
        (root/'trained.json').write_text(json.dumps(dict(steps=100000,counts=counts,best=best)))
    finally:
        workers.close()

def evaluate(folder,params,index,gui=False,seed=None,out=None):
    # New Gazebo process from the original SDF initial pose, no reset or staging.
    domain(index)
    rclpy.init()
    out=out or folder/('gui' if gui else 'test' if seed is None else f'seed{seed}')
    out.mkdir(exist_ok=True)
    io=Transport(out)
    try:
        c=RoutePolicy(params)
        with np.load(folder/'actor.npz',allow_pickle=False) as data:
            c.w=dict(data)
        msg=io.wait()
        assert stamp(msg)==0 and abs(msg.base.pose.pose.position.x)<1e-6
        with (out/'trace.jsonl').open('w') as log:
            for tick in range(6001):
                assert stamp(msg)==tick*20000000
                t=tick*.02
                pose=msg.base.pose.pose
                obs=c.observe(msg,t)
                if c.outcome or tick%25==0 or c.hold:
                    report=dict(start='full',t=t,x=pose.position.x,y=pose.position.y,z=pose.position.z,
                                steps=int(min(c.highest)),stage=c.stage,hold=c.hold,feet=list(msg.foot_x),
                                support=list(map(bool,msg.support)),tilt=math.degrees(math.acos(np.clip(-float(obs[5]),-1.,1.))),
                                result=c.outcome or "running")
                    print(json.dumps(report),file=log)
                if c.outcome:break
                act=c.actor(obs)
                c.prev=c.apply(act)
                msg=io.step(c.home+.25*c.prev)
        if c.outcome=='success':
            assert c.stage==4 and c.hold>=50 and min(c.highest)==24
        (out/'result.json').write_text(json.dumps(report,indent=2))
        print(f"验收 {folder.name}: {c.outcome} {report['steps']}/24 x={report['x']:.3f} t={t:.2f} hold={c.hold}",flush=True)
        return report
    finally:
        io.close()
        rclpy.try_shutdown()

def run_round(number,prev,params):
    root=ROOT/'runs'/f'exp{number:03d}_gazebo'
    root.mkdir(exist_ok=False)
    (root/'params.json').write_text(json.dumps(dict(previous=str(prev.relative_to(ROOT)),**params),indent=2))
    shutil.copy2(Path(__file__),root)
    record(f"Exp{number:03d} Gazebo 10 万步，接 {prev.parent.name}/{prev.name}。学习率 {params['lr']}，熵 {params['entropy']}，全程/坡前/梯前 {params['starts']}。x={params['entry']} m 起切换至 {params['speed']} m/s，首阶每脚 +{params['first']}，前脚抬跨 +{params['lift']}，居中附加 {params['center']}，登顶后 {params['brake']*.02:.2f} s 收步。")
    train(root,prev,params)
    record(f"{root.name} 已训练 100000 步。")
    return root

def batch_test(root):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    params=json.loads((root/'params.json').read_text())
    # Limit to one Gazebo instance per ROS domain, in batches.
    paths=sorted([p.parent for p in root.glob('*/actor.npz')],reverse=True)
    best=0
    for i in range(0,len(paths),8):
        with ProcessPoolExecutor(max_workers=8) as pool:
            jobs={pool.submit(evaluate,p,params,j):p for j,p in enumerate(paths[i:i+8])}
            for f in as_completed(jobs):
                result=f.result()
                best=max(best,result['steps'])
                if result['result']=='success':
                    winner=jobs[f]
                    (root/'winner.txt').write_text(winner.name+'\n')
                    record(f"{root.name}/{winner.name} 从平地出发，{result['t']:.2f} s 完成 24 级并站稳 1 s，停止训练。")
                    return winner
    record(f"{root.name} 固定起点验收最高 {best}/24 级，未通关。")
    return None

if __name__=='__main__':
    if sys.argv[1]=='round':
        number=int(sys.argv[2])
        config=json.loads(Path(sys.argv[3]).read_text())
        root=run_round(number,ROOT/config.pop("previous"),config)
        batch_test(root)
    elif sys.argv[1]=='test':
        batch_test(Path(sys.argv[2]).resolve())
    elif sys.argv[1]=='check':
        folder=Path(sys.argv[2]).resolve()
        evaluate(folder,json.loads((folder.parent/'params.json').read_text()),13)
