#!/usr/bin/env python3
"""G-NS-LIF-TEMPORAL-0116: LIF spiking temporal unit + local eligibility."""
import hashlib, json, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
SEEDS=[11601,11602,11603,11604,11605]
T=20; ALPHA=0.75; THETA=0.6; DELAY=1; REFR=2; WINDOW=4; LR=0.02; SCALE=0.55

class LIFNeuron:
    """LIF neuron with leaky membrane, threshold/reset, refractory, synaptic delay."""
    def __init__(self,alpha=ALPHA,theta=THETA,delay=DELAY,refr=REFR,reset=0.0):
        self.alpha=alpha; self.theta=theta; self.delay=delay; self.refr=refr; self.reset=reset
        self.V=0.0; self.ref=0; self.hist=[]
    def step(self, delayed_input):
        # delayed_input: weighted sum of presynaptic inputs arriving now
        if self.ref>0:
            self.ref-=1; self.V*=self.alpha
            return 0, self.V
        self.V=self.alpha*self.V+delayed_input
        if self.V>=self.theta:
            self.V=self.reset; self.ref=self.refr
            return 1, self.V
        return 0, self.V

def run_episode(W,x,alpha=ALPHA,theta=THETA,delay=DELAY,refr=REFR,learn_trace=False):
    n=len(W); Tn=len(x[0])
    lif=LIFNeuron(alpha,theta,delay,refr)
    E=[0.0]*n; pre=[0.0]*n; spikes=[]
    delay_lines=[[0]*max(1,delay) for _ in range(n)]
    for t in range(Tn):
        # shift per-synapse delay lines: output delayed input at end of line
        arr=[0.0]*n
        if delay<=0:
            arr=[float(x[j][t]) for j in range(n)]
        else:
            for j in range(n):
                delay_lines[j].append(x[j][t])
                arr[j]=float(delay_lines[j].pop(0))
        if learn_trace:
            for j in range(n): pre[j]=0.7*pre[j]+arr[j]
        inp=sum(W[j]*arr[j] for j in range(n))
        sp,_=lif.step(inp)
        if sp:
            spikes.append(t)
            if learn_trace:
                for j in range(n): E[j]+=pre[j]
    return spikes,E

def oracle_target(x,window=WINDOW):
    ts=[t for t,v in enumerate(x[0]) if v]
    for i in range(len(ts)):
        for j in range(i+1,len(ts)):
            if 1 <= ts[j]-ts[i] <= window: return 1
    return 0

def make_episode(rng,ood=False):
    x=[[0]*T for _ in range(4)]
    kind=rng.random()
    if kind<0.5:
        t1=rng.randrange(1,9); gap=rng.choice([1,2,3,4] if ood else [1,2,3]); t2=t1+gap
        x[0][t1]=1; x[0][t2]=1
    elif kind<0.75:
        x[0][rng.randrange(1,13)]=1
    elif kind<0.9:
        t1=rng.randrange(1,5); t2=t1+rng.choice([8,10,12])
        if t2<T: x[0][t1]=1; x[0][t2]=1
        else: x[0][t1]=1
    for j in (1,2,3):
        if rng.random()<0.35: x[j][rng.randrange(1,15)]=1
    return x, oracle_target(x)

def train_seed(seed,epochs=800,lr=LR,homeo=True):
    rng=random.Random(seed); W=[0.38,0.05,0.05,0.05]
    for ep in range(epochs):
        x,target=make_episode(rng,ood=False)
        spikes,E=run_episode(W,x,learn_trace=True)
        pred=1 if spikes else 0
        reward=1.0 if pred==target else -1.0
        for j in range(4):
            W[j]+=lr*reward*E[j]
            W[j]=max(-0.2,min(0.55,W[j]))
        if homeo:
            s=sum(max(0.0,w) for w in W)
            if s>0:
                f=SCALE/s
                for j in range(4): W[j]=max(-0.2,min(0.55,W[j]*f))
    return W

def eval_seed(W,seed,epochs=400,alpha=ALPHA,refr=REFR,delay=DELAY):
    rng=random.Random(seed+1000); cor=fp=fn=npos=nneg=0
    for ep in range(epochs):
        x,target=make_episode(rng,ood=True)
        spikes,_=run_episode(W,x,alpha=alpha,theta=THETA,delay=delay,refr=refr,learn_trace=False)
        pred=1 if spikes else 0
        if target: npos+=1
        else: nneg+=1
        cor+=int(pred==target); fp+=int(pred==1 and target==0); fn+=int(pred==0 and target==1)
    return {'acc':cor/epochs,'unsound':fp/max(1,nneg),'fn_rate':fn/max(1,npos),'n_pos':npos,'n_neg':nneg}

def unit_tests():
    res={}
    # temporal summation close vs far on single target channel
    def pulse_episode(times,times2=None):
        x=[[0]*T for _ in range(4)]
        for t in times: x[0][t]=1
        return x
    W=[0.5,0.0,0.0,0.0]
    sp_close,_=run_episode(W,pulse_episode([2,3]))
    sp_far,_=run_episode(W,pulse_episode([2,10]))
    res['temporal_summation']=(len(sp_close)>0 and len(sp_far)==0)
    # leaky decay
    lif=LIFNeuron(); lif.V=0.4; lif.ref=0
    # one step with zero input
    lif.step(0.0)
    res['leak']=abs(lif.V-0.4*ALPHA)<1e-9
    # refractory: strong pulse initiates spike; immediate next pulse blocked; delayed pulse fires
    lif2=LIFNeuron()
    s1,_=lif2.step(1.0); s2,_=lif2.step(1.0)  # second during refr=2
    # drain refractory: refr set to 2 on spike, second step decrements to1 (no spike); one more to0
    s3,_=lif2.step(0.0)  # refr->0
    s4,_=lif2.step(1.0)  # can fire now
    res['refractory']=(s1==1 and s2==0 and s4==1)
    # synaptic delay shifts spike time
    x_delay=[[0]*T for _ in range(4)]; x_delay[0][2]=1
    sp0,_=run_episode([1.0,0,0,0],x_delay,delay=0)
    sp3,_=run_episode([1.0,0,0,0],x_delay,delay=3)
    res['synaptic_delay']=(len(sp0)>0 and len(sp3)>0 and sp3[0]-sp0[0]==3)
    # inhibition cancels excitation
    x_inh=[[0]*T for _ in range(4)]; x_inh[0][2]=1; x_inh[1][2]=1
    sp_exc,_=run_episode([0.7,0,0,0],x_inh,delay=0)
    sp_inh,_=run_episode([0.7,-0.7,0,0],x_inh,delay=0)
    res['inhibition']=(len(sp_exc)>0 and len(sp_inh)==0)
    return {k:bool(v) for k,v in res.items()}

def main():
    t0=time.time(); checks={}; obs={}
    ut=unit_tests(); obs['unit_tests']=ut
    for k,v in ut.items(): checks[f'unit_{k}']=v
    arms=['learned','frozen','no_homeostasis','rate_integrator','no_refractory']
    res={a:[] for a in arms}; weights={}
    learned_weights=[]
    for sd in SEEDS:
        Wl=train_seed(sd,800,LR,homeo=True); learned_weights.append(Wl); weights[str(sd)]=Wl
        Wf=[0.38,0.05,0.05,0.05]
        Wnh=train_seed(sd,800,LR,homeo=False)
        res['learned'].append(eval_seed(Wl,sd))
        res['frozen'].append(eval_seed(Wf,sd))
        res['no_homeostasis'].append(eval_seed(Wnh,sd))
        res['rate_integrator'].append(eval_seed(Wl,sd,alpha=1.0))
        res['no_refractory'].append(eval_seed(Wl,sd,refr=0))
    def agg(a,key): return sum(r[key] for r in res[a])/len(res[a])
    obs['means']={a:{k:agg(a,k) for k in ['acc','unsound','fn_rate']} for a in arms}
    obs['weights']=weights
    obs['seed_accs']={a:[round(r['acc'],4) for r in res[a]] for a in arms}
    obs['min_learned_acc']=min(r['acc'] for r in res['learned'])
    checks['main_acc']=agg('learned','acc')>=0.99 and obs['min_learned_acc']>=0.98
    checks['main_unsound']=agg('learned','unsound')<=0.01
    checks['beats_frozen']=(agg('learned','acc')-agg('frozen','acc'))>=0.20
    checks['beats_no_homeostasis']=(agg('learned','acc')-agg('no_homeostasis','acc'))>=0.08
    checks['beats_rate']=(agg('learned','acc')-agg('rate_integrator','acc'))>=0.08
    checks['controls_unsound_recorded']=(obs['means']['no_homeostasis']['unsound']>0.10 and obs['means']['rate_integrator']['unsound']>0.10)
    # deterministic replay
    W1=train_seed(SEEDS[0],100,LR,True); W2=train_seed(SEEDS[0],100,LR,True)
    checks['deterministic']=(W1==W2 and eval_seed(W1,SEEDS[0],50)==eval_seed(W2,SEEDS[0],50))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds=ROOT/'data/lif_temporal_0116.json'
    ds.write_text(json.dumps({'T':T,'alpha':ALPHA,'theta':THETA,'delay':DELAY,'refr':REFR,'window':WINDOW,'lr':LR,'scale':SCALE,
        'seeds':SEEDS,'train_episodes':800,'test_episodes':400,'channels':4,'target_channel':0,
        'task':'two target-channel pulses within window<=3 -> head LIF spike; single/far/distractor -> no spike'},indent=2,sort_keys=True))
    wp=OUT/'lif_temporal_weights_0116.json'; wp.write_text(json.dumps(weights,separators=(',',':')))
    schema={'architecture':'LIF temporal neuron (leak .75, theta .6, delay 1, refract 2) + presynaptic eligibility trace + kernel reward + homeostatic synaptic scaling; 4 input channels; temporal two-pulse window 3',
            'seeds':SEEDS,'train_episodes':800,'test_episodes':400,'unit_tests':ut}
    manifest={'version':'neurosym_v0.0116','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/lif_temporal_0116.json','sha256':sha(ds)},
      'weights':{'path':'out/lif_temporal_weights_0116.json','sha256':sha(wp)},
      'source_sha256':sha(ROOT/'tools/run_lif_temporal_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0115/tools/run_memory_action_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'lif_temporal_0116_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds),manifest['weights']['sha256']==sha(wp),manifest['source_sha256']==sha(ROOT/'tools/run_lif_temporal_bench.py'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    obs['elapsed_s']=round(time.time()-t0,2); ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0116','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'lif_temporal_0116_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSLIF checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSLIF unit',ut)
    print('NSLIF means',json.dumps(obs['means'],indent=1))
    print('NSLIF seed_accs',obs['seed_accs'],'weights',weights,'elapsed',obs['elapsed_s'])
    print('G-NS-LIF-TEMPORAL-0116','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
