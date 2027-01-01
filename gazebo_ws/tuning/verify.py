"""Fresh full-course runs, optionally with a Gazebo GUI or PPO sampling."""
import argparse, json, os, signal, subprocess, time
from pathlib import Path
import numpy as np
import rounds
from rounds import ROOT, PKG, record

class SamplingPolicy(rounds.RoutePolicy):
    def __init__(self,params):
        super().__init__(params)
        self.rng=np.random.default_rng(params['sample_seed'])
        self.sigma=np.load(params['sigma'])

    def actor(self,obs):
        w=self.w
        x=np.clip((obs-w["mean"])/w["std"],-w["clip"],w["clip"]).astype(np.float32)
        for name in ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net"):
            x=w[name+".weight"]@x+w[name+".bias"]
            if name!="action_net":
                x=np.tanh(x)
        return np.clip(x+self.sigma*self.rng.standard_normal(12).astype(np.float32),-1,1)

class Viewer(rounds.Transport):
    def __init__(self,out):
        super().__init__(out)
        self.gui=subprocess.Popen(['gz','sim','-g','--gui-config',str(PKG/'worlds/route.config')],start_new_session=True)
        self.at=None
        self.followed=False

    def step(self,target):
        if self.at is None:
            self.at=time.monotonic()+3
        if self.gui.poll() is not None:
            raise KeyboardInterrupt
        if not self.followed and time.monotonic()>self.at+4:
            subprocess.Popen(['gz','topic','-t','/gui/track','-m','gz.msgs.CameraTrack','-p',
              'track_mode: FOLLOW follow_target: {name: "go2"} follow_offset: {x: -0.8 y: -1.65 z: 0.67} follow_pgain: 0.15'])
            self.followed=True
        time.sleep(max(0,self.at-time.monotonic()))
        self.at+=.02
        return super().step(target)

    def close(self):
        if self.gui.poll() is None:
            time.sleep(2)
            os.killpg(self.gui.pid,signal.SIGINT)
        super().close()

def check(folder,index,seed=None,gui=False):
    params=json.loads(((folder if folder.name=='gz' else folder.parent)/'params.json').read_text())
    original=rounds.RoutePolicy,rounds.Transport
    try:
        if seed is not None:
            params.update(sample_seed=seed,sigma=folder/'std.npy')
            rounds.RoutePolicy=SamplingPolicy
        if gui:
            rounds.Transport=Viewer
        out=folder/('gui' if gui else 'verify_'+str(time.time_ns()) if seed is None else f'seed{seed}')
        if folder.name=='gz':out=ROOT/'runs'/('verify_'+str(time.time_ns()))
        elif out.exists():out=folder/('verify_'+str(time.time_ns()))
        return rounds.evaluate(folder,params,index,gui,seed,out)
    finally:
        rounds.RoutePolicy,rounds.Transport=original

def sample(root,seed):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    paths=sorted([p.parent for p in root.glob('*/actor.npz')],reverse=True)
    for i in range(0,len(paths),8):
        with ProcessPoolExecutor(max_workers=8) as pool:
            jobs={pool.submit(check,p,j,seed):p for j,p in enumerate(paths[i:i+8])}
            for f in as_completed(jobs):
                result=f.result()
                if result['result']=='success':
                    winner=jobs[f]
                    (root/'winner.txt').write_text(f'{winner.name} {seed}\n')
                    record(f"{root.name}/{winner.name} PPO 采样种子 {seed}，从平地出发，{result['t']:.2f} s 完成 24 级并站稳 1 s，停止训练。")
                    return

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('round',type=int,nargs='?')
    parser.add_argument('--gui',action='store_true')
    parser.add_argument('--sample',type=int)
    args=parser.parse_args()
    if args.round is None:
        result=check(ROOT/"weights/gz",13,43,args.gui)
        print(result)
        raise SystemExit(0 if result["result"]=="success" else 1)
    root=ROOT/'runs'/f'exp{args.round:03d}_gazebo'
    if args.sample is not None:
        sample(root,args.sample)
    else:
        name,*seed=(root/'winner.txt').read_text().split()
        result=check(root/name,13,int(seed[0]) if seed else None,args.gui)
        print(result)
        if result['result']!='success':raise SystemExit(1)
