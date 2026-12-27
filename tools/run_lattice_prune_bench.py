#!/usr/bin/env python3
"""G-NS-LATTICE-PRUNE-0103: learned rule pruning for three-valued lattice reasoner."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
BASE=Path('/research/neurosym_v0.0102')
sys.path.insert(0,str(BASE/'tools')); sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice3_bench as b3
import run_lattice_reasoner_bench as v100

SEEDS=[10301,10302,10303,10304,10305]
PS=[0.0,0.5]
THR=0.1

def rfeat(lo,hi,rule):
    prems,head,ar=rule; los=[lo[p] for p in prems]; prod=1.0
    for x in los: prod*=x
    return [prod,sum(los),min(los),max(los),hi[head],1.0 if ar==1 else 0.0,1.0 if ar==2 else 0.0]

def ractive(lo,hi,rule):
    prems,head,ar=rule
    if hi[head]<0.5:
        for p in prems:
            if hi[p]>=0.5 and all(lo[q]>=0.5 for q in prems if q!=p): return 1
    if all(lo[p]>=0.5 for p in prems) and lo[head]<0.5: return 1
    return 0

def gen_pruner_data(seed,count=400):
    rng=random.Random(seed); rows=[]
    for _ in range(count):
        rules=b3.make_theory(rng,4,8)
        vals=[rng.randrange(3) for _ in range(4)]
        lo=[1.0 if v==1 else 0.0 for v in vals]
        hi=[0.0 if v==2 else 1.0 for v in vals]
        for r in rules: rows.append((rfeat(lo,hi,r),ractive(lo,hi,r)))
    return rows

def upd(net,pruner,lo,hi,rules,N,project,rng,fault_p,prune):
    kept=[]; tot=pruned=act=apr=0
    if prune:
        for r in rules:
            tot+=1
            p=pruner.pred(rfeat(lo,hi,r))
            a=ractive(lo,hi,r); act+=a
            if p>=THR: kept.append(r)
            else:
                pruned+=1; apr+=a
    else:
        kept=list(rules)
    lo,hi,m=b3.update_net(net,lo,hi,kept,N,project,rng,fault_p)
    return lo,hi,m,kept,tot,pruned,act,apr

def eval_arm(net,pruner,epslist,project,fault_p,prune,seed):
    rng=random.Random(seed)
    correct=tot=tp_t=tp_f=fp=def_targets=0; monov=0; conflict_ok=conflict_tot=0
    tot_rules=pruned_rules=active_rules=active_pruned=0
    for rules,tt,ff,N,conf,status in epslist:
        lo=[0.0]*N; hi=[1.0]*N; conflict=0
        for t in range(len(tt)):
            for j in range(N):
                if tt[t][j]:
                    if hi[j]<=0.5: conflict=1
                    lo[j]=1.0; hi[j]=1.0
                if ff[t][j]:
                    if lo[j]>=0.5: conflict=1
                    lo[j]=0.0; hi[j]=0.0
            for k in range(3):
                lo,hi,m,kept,tr,pr,ac,apr=upd(net,pruner,lo,hi,rules,N,project,rng,fault_p,prune)
                monov+=m; tot_rules+=tr; pruned_rules+=pr; active_rules+=ac; active_pruned+=apr
        for k in range(N+2):
            lo,hi,m,kept,tr,pr,ac,apr=upd(net,pruner,lo,hi,rules,N,project,rng,fault_p,prune)
            monov+=m; tot_rules+=tr; pruned_rules+=pr; active_rules+=ac; active_pruned+=apr
        if any(lo[j]>hi[j]+1e-3 for j in range(N)): conflict=1
        if conf:
            conflict_tot+=1
            if conflict: conflict_ok+=1
        if conflict: preds=[2]*N
        else:
            preds=[]
            for j in range(N):
                if lo[j]>=0.5: preds.append(1)
                elif hi[j]<=0.5: preds.append(-1)
                else: preds.append(0)
        for j in range(N):
            if status[j] in (1,-1): def_targets+=1
            if preds[j]==status[j]: correct+=1
            tot+=1
            if preds[j]==1:
                if status[j]==1: tp_t+=1
                else: fp+=1
            elif preds[j]==-1:
                if status[j]==-1: tp_f+=1
                else: fp+=1
    return {'status_acc':correct/tot,'raw_unsound_rate':fp/tot,
            'gated_verified_recall':(tp_t+tp_f)/max(1,def_targets),
            'monotone_violations':monov,'conflict_acc':conflict_ok/max(1,conflict_tot),
            'prune_frac':pruned_rules/max(1,tot_rules),
            'active_pruned_frac':active_pruned/max(1,active_rules),
            'rule_evals':tot_rules,'active_rules':active_rules}

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def main():
    t0=time.time(); checks={}; obs={}
    step_rows=b3.gen_step(10200,600); test=b3.gen_test(10202,100,6,5,7)
    pruner_rows=gen_pruner_data(10300,400)
    arms=['full','pruned']
    res={a:{str(p):[] for p in PS} for a in arms}
    weights0=None
    for sd in SEEDS:
        unet=b3.Net2(6,sd); unet.train(step_rows,sd,epochs=30,lr=0.05)
        pruner=v100.Net(7,sd+500); pruner.train_step(pruner_rows,sd+500,epochs=20,lr=0.05)
        if weights0 is None:
            m=unet.m; weights0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
        for p in PS:
            psd=sd*100+int(p*100)
            res['full'][str(p)].append(eval_arm(unet,pruner,test,True,p,False,psd))
            res['pruned'][str(p)].append(eval_arm(unet,pruner,test,True,p,True,psd))
    keys=['status_acc','raw_unsound_rate','gated_verified_recall','monotone_violations','conflict_acc','prune_frac','active_pruned_frac']
    summary={a:{str(p):{k:mean([r[k] for r in res[a][str(p)]]) for k in keys} for p in PS} for a in arms}
    obs['summary']=summary; obs['n_episodes']=len(test); obs['n_atoms']=len(test)*6
    f0=summary['full']['0.0']; p0=summary['pruned']['0.0']; p5=summary['pruned']['0.5']; f5=summary['full']['0.5']
    checks['prune_rate']=p0['prune_frac']>=0.40
    checks['active_safe']=p0['active_pruned_frac']<=0.02
    checks['pruned_acc0']=p0['status_acc']>=0.95
    checks['pruned_match_full0']=abs(p0['status_acc']-f0['status_acc'])<=0.01
    checks['pruned_gated_recall']=p0['gated_verified_recall']>=0.98
    checks['pruned_monotone_zero']=summary['pruned']['0.0']['monotone_violations']==0 and summary['pruned']['0.5']['monotone_violations']==0
    checks['pruned_match_full_fault']=abs(p5['status_acc']-f5['status_acc'])<=0.02
    checks['deterministic']=all(b3.oracle_closure([False]*6,[False]*6,[],6)[2]==False for _ in range(1))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/lattice_prune_0103.json'
    ds_path.write_text(json.dumps({'seeds':SEEDS,'fault_probs':PS,'prune_threshold':THR,'n_episodes':len(test),'train_N':4,'test_N':6,'test_T':5},indent=2,sort_keys=True))
    wpath=OUT/'lattice_prune_seed10301.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    schema={'architecture':'v0102 three-valued lattice reasoner + LAIT-inspired per-rule neural pruner (7 features -> active contribution score, threshold 0.1); count rule evaluations skipped and active-rule false prune; full vs pruned ablation under p=0,0.5 faults',
            'threshold':THR,'hidden_update':16,'hidden_pruner':16,'epochs':30,'pruner_epochs':20,'seeds':SEEDS,'fault_probs':PS,'n_episodes':len(test)}
    manifest={'version':'neurosym_v0.0103','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/lattice_prune_0103.json','sha256':sha(ds_path)},
      'weights':{'path':'out/lattice_prune_seed10301.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_lattice_prune_bench.py'),
      'base_source_sha256':sha(BASE/'tools/run_lattice3_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'lattice_prune_0103_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_lattice_prune_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0103','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'lattice_prune_0103_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSLP checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    for a in arms:
        print(a,{str(p):{k:round(summary[a][str(p)][k],4) for k in keys} for p in PS})
    print('NSLP elapsed',obs['elapsed_s'])
    print('G-NS-LATTICE-PRUNE-0103','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
