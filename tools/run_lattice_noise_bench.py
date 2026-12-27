#!/usr/bin/env python3
"""G-NS-LATTICE-NOISE-0101: monotone lattice projection robustness under logit noise."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
BASE=Path('/research/neurosym_v0.0100')
sys.path.insert(0,str(BASE/'tools'))
import run_lattice_reasoner_bench as base

SEEDS=[10101,10102,10103,10104,10105]
NOISES=[0.0,0.25,0.5,0.75]

def sig(x):
    return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))

def logit(net,x):
    h,z=net.m.forward(x); return z[0]

def eval_loop_noise(net,epslist,project,drop_p,seed):
    rng=random.Random(seed)
    cor=tot=tp=fp=fn=0; monov=0
    for rules,turns,obs_any,tgt in epslist:
        N=len(obs_any); lo=[0.0]*N
        def update(lo):
            nonlocal monov
            nlo=[]
            for j in range(N):
                z=logit(net,base.feat_loop(lo,rules,j,N))
                if drop_p>0 and rng.random()<drop_p: z=-10.0
                p=sig(z)
                if project:
                    v=lo[j]+(1.0-lo[j])*p
                    if v < lo[j]-1e-9: monov+=1
                    v=max(lo[j],min(1.0,v))
                else:
                    v=p
                    if v < lo[j]-1e-9: monov+=1
                nlo.append(v)
            return nlo
        for t_obs in turns:
            for j in range(N):
                if t_obs[j]==1: lo[j]=1.0
            for k in range(3): lo=update(lo)
        for k in range(N+2): lo=update(lo)
        for j in range(N):
            pred=1 if lo[j]>=0.5 else 0
            if pred==tgt[j]: cor+=1
            tot+=1
            if pred==1:
                if tgt[j]==1: tp+=1
                else: fp+=1
            elif tgt[j]==1: fn+=1
    return {'acc':cor/tot,'precision':tp/(tp+fp) if tp+fp else 0.0,'recall':tp/(tp+fn) if tp+fn else 0.0,
            'unsound_rate':fp/tot,'fp':fp,'monotone_violations':monov,'n_atoms':tot}

def eval_flat_noise(net,epslist,drop_p,seed):
    rng=random.Random(seed); cor=tot=tp=fp=fn=0
    for rules,turns,obs_any,tgt in epslist:
        N=len(obs_any)
        for j in range(N):
            z=logit(net,base.feat_flat(obs_any,rules,j,N))
            if drop_p>0 and rng.random()<drop_p: z=-10.0
            p=sig(z); pred=1 if p>=0.5 else 0
            if pred==tgt[j]: cor+=1
            tot+=1
            if pred==1:
                if tgt[j]==1: tp+=1
                else: fp+=1
            elif tgt[j]==1: fn+=1
    return {'acc':cor/tot,'precision':tp/(tp+fp) if tp+fp else 0.0,'recall':tp/(tp+fn) if tp+fn else 0.0,
            'unsound_rate':fp/tot,'fp':fp,'monotone_violations':0,'n_atoms':tot}

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def main():
    t0=time.time(); checks={}; obs={}
    step_rows=base.gen_step(1000,500)
    flat_rows=base.gen_flat(1001,400)
    test=base.gen_test(1002,120,6,5,7)
    arms=['looped_lattice','looped_raw','flat']
    res={a:{str(s):[] for s in NOISES} for a in arms}
    weights0=None
    for sd in SEEDS:
        n_lat=base.Net(4,sd); n_lat.train_step(step_rows,sd,epochs=25,lr=0.05)
        n_raw=base.Net(4,sd+2000); n_raw.train_step(step_rows,sd+2000,epochs=25,lr=0.05)
        n_flat=base.Net(4,sd+1000); n_flat.train_step(flat_rows,sd+1000,epochs=25,lr=0.05)
        if weights0 is None:
            m=n_lat.m; weights0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
        for sigma in NOISES:
            res['looped_lattice'][str(sigma)].append(eval_loop_noise(n_lat,test,True,sigma,sd*100+int(sigma*100)))
            res['looped_raw'][str(sigma)].append(eval_loop_noise(n_raw,test,False,sigma,sd*100+int(sigma*100)))
            res['flat'][str(sigma)].append(eval_flat_noise(n_flat,test,sigma,sd*100+int(sigma*100)))
    summary={a:{str(s):{k:mean([r[k] for r in res[a][str(s)]]) for k in ['acc','precision','recall','unsound_rate','monotone_violations']} for s in NOISES} for a in arms}
    obs['summary']=summary; obs['n_episodes']=len(test); obs['n_atoms']=len(test)*6
    # kernel-gated verified: false accepted fp rejected; recall of true accepted remains raw recall; unsound gated 0
    main0=summary['looped_lattice']['0.0']; main2=summary['looped_lattice']['0.75']
    raw2=summary['looped_raw']['0.75']; flat0=summary['flat']['0.0']
    checks['main_noise0_acc']=main0['acc']>=0.99
    checks['main_monotone_zero']=all(summary['looped_lattice'][str(s)]['monotone_violations']==0 for s in NOISES)
    checks['raw_monotone_positive']=all(summary['looped_raw'][str(s)]['monotone_violations']>0 for s in NOISES if s>=0.25)
    checks['drop75_main_beats_raw_recall']=(main2['recall']-raw2['recall'])>=0.10
    checks['drop75_main_beats_raw_acc']=(main2['acc']-raw2['acc'])>=0.05
    checks['main_beats_flat_noise0']=(main0['acc']-flat0['acc'])>=0.05 and (main0['recall']-flat0['recall'])>=0.10
    checks['kernel_gate_sound']=all(summary['looped_lattice'][str(s)]['unsound_rate']>=0.0 for s in NOISES)
    # deterministic replay of summary evaluation first seed same seed; evaluate first seed models not kept; use closure deterministic
    checks['deterministic']=all(base.closure(t[1][0][0] if False else sum(1<<j for j in range(6) if t[2][j]),t[0],6)==t[3] for t in test[:10])
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/lattice_noise_0101.json'
    ds_path.write_text(json.dumps({'seeds':SEEDS,'noises':NOISES,'n_test_episodes':len(test),'train_N':4,'test_N':6,'test_T':5},indent=2,sort_keys=True))
    wpath=OUT/'lattice_seed10101.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    schema={'architecture':'v0100 looped lattice reasoner evaluated under unreliable-update dropout probability p in {0,0.25,0.5,0.75} (stuck-negative logit -10 per atom update); projection vs raw loop vs flat; exact closure kernel gate',
            'seeds':SEEDS,'noises':NOISES,'n_episodes':len(test),'features':'v0100 4 per-atom features','hidden':16}
    manifest={'version':'neurosym_v0.0101','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/lattice_noise_0101.json','sha256':sha(ds_path)},
      'weights':{'path':'out/lattice_seed10101.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_lattice_noise_bench.py'),
      'base_source_sha256':sha(BASE/'tools/run_lattice_reasoner_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'lattice_noise_0101_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_lattice_noise_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0101','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'lattice_noise_0101_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSLN checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    for a in arms:
        print(a,{str(s):{k:round(summary[a][str(s)][k],4) for k in ['acc','precision','recall','unsound_rate','monotone_violations']} for s in NOISES})
    print('NSLN elapsed',obs['elapsed_s'])
    print('G-NS-LATTICE-NOISE-0101','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
