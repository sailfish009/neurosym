#!/usr/bin/env python3
"""G-NS-TEMPORAL-Q16-0117: Q16 temporal-only LIF-lite + Maru Q16 parity."""
import hashlib, json, os, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
SEEDS=[11701,11702,11703,11704,11705]; Q=65536
ALPHA=49152; THETA=39322; DELAY=1; REFR=2; PRE=45875; LR=1311; SCALE=36045; CLAMP_LO=-13107; CLAMP_HI=36045
T=20; WINDOW=4

def qmul(a,b):
    x=a*b
    return (x+32768)//Q if x>=0 else -((-x+32768)//Q)

def run_ep(W,x,alpha=ALPHA,theta=THETA,delay=DELAY,refr=REFR,trace=False):
    V=0; ref=0; spikes=[]; E=[0]*4; pre=[0]*4
    for t in range(T):
        arr=[0]*4
        if delay<=0:
            arr=[x[j][t] for j in range(4)]
        else:
            for j in range(4):
                td=t-delay; arr[j]=x[j][td] if td>=0 else 0
        if trace:
            for j in range(4): pre[j]=qmul(PRE,pre[j]) + (Q if arr[j] else 0)
        if ref>0:
            ref-=1; V=qmul(alpha,V); continue
        inp=0
        for j in range(4):
            if arr[j]: inp+=W[j]
        V=qmul(alpha,V)+inp
        if V>=theta:
            spikes.append(t); V=0; ref=refr
            if trace:
                for j in range(4): E[j]+=pre[j]
    return spikes,E

def oracle(x,window=WINDOW):
    ts=[t for t,v in enumerate(x[0]) if v]
    return any(1<=ts[j]-ts[i]<=window for i in range(len(ts)) for j in range(i+1,len(ts)))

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
    return x, (1 if oracle(x) else 0)

def train_seed(seed,epochs=1000,homeo=True):
    rng=random.Random(seed); W=[24904,3277,3277,3277]
    for ep in range(epochs):
        x,target=make_episode(rng,False); spikes,E=run_ep(W,x,trace=True); pred=1 if spikes else 0
        reward=1 if pred==target else -1
        for j in range(4):
            d=qmul(LR,E[j])
            if reward<0: d=-d
            W[j]=max(CLAMP_LO,min(CLAMP_HI,W[j]+d))
        if homeo:
            s=sum(max(0,w) for w in W)
            if s>0:
                f=(SCALE*Q)//s
                for j in range(4): W[j]=max(CLAMP_LO,min(CLAMP_HI,qmul(W[j],f)))
    return W

def eval_seed(W,seed,epochs=400,alpha=ALPHA,refr=REFR):
    rng=random.Random(seed+1000); cor=fp=fn=npos=nneg=0
    for ep in range(epochs):
        x,target=make_episode(rng,True); spikes,_=run_ep(W,x,alpha=alpha,refr=refr)
        pred=1 if spikes else 0
        if target: npos+=1
        else: nneg+=1
        cor+=int(pred==target); fp+=int(pred==1 and target==0); fn+=int(pred==0 and target==1)
    return {'acc':cor/epochs,'unsound':fp/max(1,nneg),'fn_rate':fn/max(1,npos)}

def unit_tests():
    res={}
    W=[32768,0,0,0]  # 0.5
    x=[[0]*T for _ in range(4)]; x[0][2]=1; x[0][3]=1
    sp_close,_=run_ep(W,x)
    x2=[[0]*T for _ in range(4)]; x2[0][2]=1; x2[0][10]=1
    sp_far,_=run_ep(W,x2)
    res['temporal_summation']=(len(sp_close)>0 and len(sp_far)==0)
    # leak via one-step V with alpha Q16
    V=qmul(ALPHA, 0.4*Q); res['leak']=(V==qmul(ALPHA,26214))
    # refractory unit: strong pulse at t=2 spikes; immediate next pulse cannot; after refr can
    x3=[[0]*T for _ in range(4)]; x3[0][2]=1; x3[0][3]=1; x3[0][6]=1
    Wn=[45875,0,0,0] # 0.7
    sp3,_=run_ep(Wn,x3,delay=0)
    res['refractory']=(len(sp3)==2 and sp3[0]==2 and sp3[1]==6)
    # delay shifts spike by D
    x4=[[0]*T for _ in range(4)]; x4[0][2]=1
    sp0,_=run_ep([45875,0,0,0],x4,delay=0)
    spd,_=run_ep([45875,0,0,0],x4,delay=3)
    res['synaptic_delay']=(len(sp0)>0 and len(spd)>0 and spd[0]-sp0[0]==3)
    # inhibition
    x5=[[0]*T for _ in range(4)]; x5[0][2]=1; x5[1][2]=1
    sp_e,_=run_ep([45875,0,0,0],x5,delay=0)
    sp_i,_=run_ep([45875,-45875,0,0],x5,delay=0)
    res['inhibition']=(len(sp_e)>0 and len(sp_i)==0)
    return {k:bool(v) for k,v in res.items()}

def write_maru_data(weights):
    # 5 weight seeds x 12 fixed OOD episodes = 60 rows
    rng=random.Random(11799); eps=[]
    eid=0
    for wid in range(len(SEEDS)):
        for k in range(12):
            x,target=make_episode(rng,True)
            masks=[]
            for j in range(4):
                m=0
                for t,v in enumerate(x[j]):
                    if v: m|=1<<t
                masks.append(m)
            eps.append((eid,wid,masks,target)); eid+=1
    def lisp_list(xs): return '(list '+' '.join(str(v) for v in xs)+')'
    wlines=[]
    for W in weights:
        wlines.append(lisp_list(W))
    elines=[]
    for eid,wid,masks,target in eps:
        elines.append(f"  (list {eid} {wid} {lisp_list(masks)} {target})")
    data='(define TQ-WEIGHTS (list\n  '+'\n  '.join(wlines)+'))\n'
    data+='(define TQ-EPISODES (list\n'+'\n'.join(elines)+'\n))\n'
    p=ROOT/'data/temporal_q16_0117.l'; p.write_text(data)
    return p,eps

def main():
    t0=time.time(); checks={}; obs={}
    ut=unit_tests(); obs['unit_tests']=ut
    for k,v in ut.items(): checks[f'unit_{k}']=v
    arms=['learned','frozen','no_homeostasis','rate_integrator','no_refractory']
    res={a:[] for a in arms}; learned_weights=[]; weights={}
    for sd in SEEDS:
        Wl=train_seed(sd,1000,homeo=True); learned_weights.append(Wl); weights[str(sd)]=Wl
        Wf=[24904,3277,3277,3277]
        Wnh=train_seed(sd,1000,homeo=False)
        res['learned'].append(eval_seed(Wl,sd))
        res['frozen'].append(eval_seed(Wf,sd))
        res['no_homeostasis'].append(eval_seed(Wnh,sd))
        res['rate_integrator'].append(eval_seed(Wl,sd,alpha=Q))
        res['no_refractory'].append(eval_seed(Wl,sd,refr=0))
    def agg(a,key): return sum(r[key] for r in res[a])/len(res[a])
    obs['means']={a:{k:agg(a,k) for k in ['acc','unsound','fn_rate']} for a in arms}
    obs['seed_accs']={a:[round(r['acc'],4) for r in res[a]] for a in arms}
    obs['weights']=weights; obs['min_learned_acc']=min(r['acc'] for r in res['learned'])
    checks['main_acc']=agg('learned','acc')>=0.99 and obs['min_learned_acc']>=0.98
    checks['main_unsound']=agg('learned','unsound')<=0.01
    checks['beats_frozen']=(agg('learned','acc')-agg('frozen','acc'))>=0.20
    checks['beats_no_homeostasis']=(agg('learned','acc')-agg('no_homeostasis','acc'))>=0.08
    checks['beats_rate']=(agg('learned','acc')-agg('rate_integrator','acc'))>=0.08
    checks['controls_unsound_recorded']=(obs['means']['no_homeostasis']['unsound']>0.10 and obs['means']['rate_integrator']['unsound']>0.10)
    W1=train_seed(SEEDS[0],100,True); W2=train_seed(SEEDS[0],100,True)
    checks['deterministic']=(W1==W2 and eval_seed(W1,SEEDS[0],50)==eval_seed(W2,SEEDS[0],50))
    # Maru Q16 parity
    datapath,eps=write_maru_data(learned_weights)
    maru=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
    files=[str(ROOT/'src/neurosym/temporal_q16.l'),str(datapath)]
    script=OUT/'tmp_tq_run_0117.l'; script.write_text('(tq-run-all)\n')
    cmd=[str(MARU/'runtime/maru-socket')]+maru+files+[str(script)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
    out=(p.stdout or '')+(p.stderr or ''); (OUT/'temporal_q16_0117_maru.txt').write_text(out)
    obs['maru_rc']=p.returncode
    mrows={}
    for m in re.finditer(r'@@TQ-ROW \(tq (\d+) (\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+)\)@@',out):
        eid=int(m.group(1)); mrows[eid]=tuple(int(m.group(i)) for i in range(2,8))
    # Python reference on same data
    pyrows={}; Wl=learned_weights
    for eid,wid,masks,target in eps:
        x=[[ (masks[j]>>t)&1 for t in range(T)] for j in range(4)]
        sp,E=run_ep(Wl[wid],x,trace=True)
        pyrows[eid]=(len(sp), sp[0] if sp else -1, E[0],E[1],E[2],E[3])
    def parse_maru_row(v): return v
    # mrows has (spikes, first, E0,E1,E2,E3)
    obs['n_maru_rows']=len(mrows); obs['n_maru_expected']=len(eps)
    checks['maru_rows']=(p.returncode==0 and len(mrows)==len(eps))
    checks['maru_parity']=(all(k in mrows and mrows[k]==pyrows[k] for k in pyrows))
    # deterministic Maru replay
    p2=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
    out2=(p2.stdout or '')+(p2.stderr or '')
    checks['maru_deterministic']=(p2.returncode==0 and out2==out)
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds=ROOT/'data/temporal_q16_0117.json'
    ds.write_text(json.dumps({'T':T,'alpha_q':ALPHA,'theta_q':THETA,'delay':DELAY,'refr':REFR,'window':WINDOW,'pre_q':PRE,'lr_q':LR,'scale_q':SCALE,'seeds':SEEDS,'train_episodes':1000,'test_episodes':400,'maru_episodes':len(eps)},indent=2,sort_keys=True))
    wp=OUT/'temporal_q16_weights_0117.json'; wp.write_text(json.dumps(weights,separators=(',',':')))
    schema={'architecture':'temporal-only Q16 LIF-lite: leak alpha=0.75, delay 1, threshold .6, reset, refractory 2, eligibility trace pre=.7, local kernel-reward update, homeostatic scaling; Maru Q16 forward+trace port; no E/I circuit/AdEx/neuromodulation/structural plasticity/event queue','seeds':SEEDS,'unit_tests':ut,'maru_episodes':len(eps)}
    manifest={'version':'neurosym_v0.0117','runtime':'pure Python stdlib CPU + maru_v0.0029 Q16 CPU',
      'dataset':{'path':'data/temporal_q16_0117.json','sha256':sha(ds)},
      'weights':{'path':'out/temporal_q16_weights_0117.json','sha256':sha(wp)},
      'maru_data':{'path':'data/temporal_q16_0117.l','sha256':sha(datapath)},
      'source_sha256':sha(ROOT/'tools/run_temporal_q16_bench.py'),
      'maru_source_sha256':sha(ROOT/'src/neurosym/temporal_q16.l'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0116/tools/run_lif_temporal_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'temporal_q16_0117_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds),manifest['weights']['sha256']==sha(wp),manifest['maru_data']['sha256']==sha(datapath),manifest['source_sha256']==sha(ROOT/'tools/run_temporal_q16_bench.py'),manifest['maru_source_sha256']==sha(ROOT/'src/neurosym/temporal_q16.l'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    obs['elapsed_s']=round(time.time()-t0,2); ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0117','runtime':'pure Python stdlib CPU + maru_v0.0029 Q16 CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'temporal_q16_0117_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSTQ checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSTQ unit',ut)
    print('NSTQ means',json.dumps(obs['means'],indent=1))
    print('NSTQ seed_accs',obs['seed_accs'],'maru_rows',obs['n_maru_rows'],'maru_rc',obs['maru_rc'],'elapsed',obs['elapsed_s'])
    print('G-NS-TEMPORAL-Q16-0117','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
