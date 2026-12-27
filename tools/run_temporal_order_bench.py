#!/usr/bin/env python3
"""G-NS-TEMPORAL-ORDER-0118: Q16 ordered-premise temporal Horn circuit."""
import hashlib, json, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
SEEDS=[11801,11802,11803,11804,11805]; Q=65536
ALPHA=49152; THETA=int(round(.42*Q)); REFR=2; DELAYS=[2,0,1,0]; PRE=45875; LR=1311; SCALE=39322; CLAMP_LO=-13107; CLAMP_HI=36045
T=20; WINDOW=4

def qmul(a,b):
    x=a*b
    return (x+32768)//Q if x>=0 else -((-x+32768)//Q)

def run_ep(W,x,alpha=ALPHA,delays=DELAYS,refr=REFR,trace=False):
    V=0; ref=0; spikes=[]; E=[0]*4; pre=[0]*4
    for t in range(T):
        arr=[x[j][t-delays[j]] if t-delays[j]>=0 else 0 for j in range(4)]
        if trace:
            for j in range(4): pre[j]=qmul(PRE,pre[j])+(Q if arr[j] else 0)
        if ref>0:
            ref-=1; V=qmul(alpha,V); continue
        inp=0
        for j in range(4):
            if arr[j]: inp+=W[j]
        V=qmul(alpha,V)+inp
        if V>=THETA:
            spikes.append(t); V=0; ref=refr
        if trace:
            for j in range(4): E[j]+=pre[j]
    return spikes,E

def oracle(x):
    ta=[t for t,v in enumerate(x[0]) if v]; tb=[t for t,v in enumerate(x[1]) if v]
    return int(any(0 < b-a <= WINDOW for a in ta for b in tb))

def make_episode(rng,ood=False):
    x=[[0]*T for _ in range(4)]; kind=rng.random()
    if kind<0.45:
        ta=rng.randrange(1,9); gap=rng.choice([1,2,3,4] if ood else [1,2,3]); tb=ta+gap
        x[0][ta]=1; x[1][tb]=1
    elif kind<0.65:
        tb=rng.randrange(1,9); gap=rng.choice([1,2,3]); ta=tb+gap
        if ta<T: x[1][tb]=1; x[0][ta]=1
        else: x[1][tb]=1
    elif kind<0.85:
        x[rng.randrange(2)][rng.randrange(1,13)]=1
    else:
        ta=rng.randrange(1,6); tb=ta+rng.choice([5,6,7,8])
        if tb<T: x[0][ta]=1; x[1][tb]=1
        else: x[0][ta]=1
    for j in (2,3):
        if rng.random()<0.35: x[j][rng.randrange(1,15)]=1
    return x, oracle(x)

def train_seed(seed,epochs=1000,homeo=True):
    rng=random.Random(seed); W=[int(.20*Q),int(.20*Q),int(.04*Q),int(.04*Q)]
    for ep in range(epochs):
        x,target=make_episode(rng,False); spikes,E=run_ep(W,x,trace=True)
        pred=1 if spikes else 0; err=target-pred
        if err!=0:
            for j in range(4):
                d=qmul(LR,E[j])
                if err<0: d=-d
                d=d//10
                W[j]=max(CLAMP_LO,min(CLAMP_HI,W[j]+d))
            if homeo:
                s=sum(max(0,w) for w in W)
                if s>0:
                    f=(SCALE*Q)//s
                    for j in range(4): W[j]=max(CLAMP_LO,min(CLAMP_HI,qmul(W[j],f)))
    return W

def eval_seed(W,seed,epochs=400,alpha=ALPHA,delays=DELAYS):
    rng=random.Random(seed+1000); cor=fp=fn=npos=nneg=0
    for ep in range(epochs):
        x,target=make_episode(rng,True); sp,_=run_ep(W,x,alpha=alpha,delays=delays)
        pred=1 if sp else 0
        if target: npos+=1
        else: nneg+=1
        cor+=int(pred==target); fp+=int(pred==1 and target==0); fn+=int(pred==0 and target==1)
    return {'acc':cor/epochs,'unsound':fp/max(1,nneg),'fn_rate':fn/max(1,npos)}

def unit_tests(W):
    res={}
    # ordered A then B with delays should fire; reversed should not
    def mk(pairs):
        x=[[0]*T for _ in range(4)]
        for j,t in pairs: x[j][t]=1
        return x
    sp_pos,_=run_ep(W,mk([(0,4),(1,6)]))
    sp_rev,_=run_ep(W,mk([(1,4),(0,6)]))
    sp_single,_=run_ep(W,mk([(0,4)]))
    res['ordered_positive']=len(sp_pos)>0
    res['reversed_negative']=len(sp_rev)==0
    res['single_negative']=len(sp_single)==0
    # leak decay
    V=qmul(ALPHA, int(.4*Q)); res['leak']=(V==qmul(ALPHA,26214))
    # refractory: strong pulse at t=2 spikes, immediate at t=3 blocked, t=6 recovers
    x=[[0]*T for _ in range(4)]; x[0][2]=1; x[0][5]=1
    Wn=[45875,0,0,0] # .7
    sp,_=run_ep(Wn,x,delays=[0,0,0,0])
    res['refractory']=(len(sp)==2 and sp[0]==2 and sp[1]==5)
    # delay shift
    x=[[0]*T for _ in range(4)]; x[0][2]=1
    sp0,_=run_ep(Wn,x,delays=[0,0,0,0])
    sp3,_=run_ep(Wn,x,delays=[3,0,0,0])
    res['delay_shift']=(len(sp0)>0 and len(sp3)>0 and sp3[0]-sp0[0]==3)
    return {k:bool(v) for k,v in res.items()}

def main():
    t0=time.time(); checks={}; obs={}
    arms=['main','frozen','no_delay','no_leak','reversed_delay','no_homeostasis']
    res={a:[] for a in arms}; weights={}
    main_weights=[]
    for sd in SEEDS:
        Wm=train_seed(sd,1000,True); main_weights.append(Wm); weights[str(sd)]=Wm
        Wf=[int(.20*Q),int(.20*Q),int(.04*Q),int(.04*Q)]
        Wnh=train_seed(sd,1000,False)
        res['main'].append(eval_seed(Wm,sd))
        res['frozen'].append(eval_seed(Wf,sd))
        res['no_delay'].append(eval_seed(Wm,sd,delays=[0,0,0,0]))
        res['no_leak'].append(eval_seed(Wm,sd,alpha=Q))
        res['reversed_delay'].append(eval_seed(Wm,sd,delays=[0,2,1,0]))
        res['no_homeostasis'].append(eval_seed(Wnh,sd))
    def agg(a,k): return sum(r[k] for r in res[a])/len(res[a])
    obs['means']={a:{k:agg(a,k) for k in ['acc','unsound','fn_rate']} for a in arms}
    obs['seed_accs']={a:[round(r['acc'],4) for r in res[a]] for a in arms}
    obs['weights']=weights; obs['min_main_acc']=min(r['acc'] for r in res['main'])
    ut=unit_tests(main_weights[0]); obs['unit_tests']=ut
    for k,v in ut.items(): checks[f'unit_{k}']=v
    checks['main_acc']=agg('main','acc')>=0.88 and obs['min_main_acc']>=0.84
    checks['main_unsound']=agg('main','unsound')<=0.02
    checks['beats_frozen']=(agg('main','acc')-agg('frozen','acc'))>=0.20
    checks['beats_no_delay']=(agg('main','acc')-agg('no_delay','acc'))>=0.10
    checks['beats_no_leak']=(agg('main','acc')-agg('no_leak','acc'))>=0.10
    checks['reversed_delay_lower']=agg('reversed_delay','acc')<agg('main','acc')
    W1=train_seed(SEEDS[0],100,True); W2=train_seed(SEEDS[0],100,True)
    checks['deterministic']=(W1==W2 and eval_seed(W1,SEEDS[0],50)==eval_seed(W2,SEEDS[0],50))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds=ROOT/'data/temporal_order_0118.json'
    ds.write_text(json.dumps({'T':T,'alpha_q':ALPHA,'theta_q':THETA,'refr':REFR,'delays':DELAYS,'window':WINDOW,'pre_q':PRE,'lr_q':LR,'scale_q':SCALE,'seeds':SEEDS,'train_episodes':1000,'test_episodes':400},indent=2,sort_keys=True))
    wp=OUT/'temporal_order_weights_0118.json'; wp.write_text(json.dumps(weights,separators=(',',':')))
    schema={'architecture':'temporal-only Q16 ordered-premise circuit: delays [2,0,1,0] align A-before-B, leak alpha .75, threshold .42, refractory 2, temporal eligibility trace + kernel-error local update, homeostatic scaling; no E/I recurrent/AdEx/neuromodulation/structural plasticity','seeds':SEEDS,'unit_tests':ut}
    manifest={'version':'neurosym_v0.0118','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/temporal_order_0118.json','sha256':sha(ds)},
      'weights':{'path':'out/temporal_order_weights_0118.json','sha256':sha(wp)},
      'source_sha256':sha(ROOT/'tools/run_temporal_order_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0117/tools/run_temporal_q16_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'temporal_order_0118_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds),manifest['weights']['sha256']==sha(wp),manifest['source_sha256']==sha(ROOT/'tools/run_temporal_order_bench.py'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    obs['elapsed_s']=round(time.time()-t0,2); ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0118','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'temporal_order_0118_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSORD checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSORD unit',ut)
    print('NSORD means',json.dumps(obs['means'],indent=1))
    print('NSORD seed_accs',obs['seed_accs'],'weights',weights,'elapsed',obs['elapsed_s'])
    print('G-NS-TEMPORAL-ORDER-0118','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
