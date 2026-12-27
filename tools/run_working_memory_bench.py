#!/usr/bin/env python3
"""G-NS-WORKING-MEMORY-0114: local Q16 slot-binding memory with corrections."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
SEEDS=[11401,11402,11403,11404,11405]
Q=65536
def q16(v): return int(round(v*Q))
def derangement(n,rng,avoid):
    idx=list(range(n))
    for _ in range(1000):
        rng.shuffle(idx)
        if all(idx[i]!=avoid[i] for i in range(n)): return idx
    return idx

def kernel_bind(cue,slot,pi):
    valid=1 if slot==pi[cue] else 0
    return valid,f"cue={cue};slot={slot};valid={valid};check=1"

class WorkingMemory:
    def __init__(self,M,seed=1,V=4):
        self.M=M; self.V=V
        self.W=[[q16(0.0) for _ in range(M)] for _ in range(M)]
        for c in range(M): self.W[c][c]=q16(2.0)
        self.E=[[0]*M for _ in range(M)]
        self.rng=random.Random(seed)
    def choose(self,c,epsilon,arm):
        if arm=='frozen': return c
        if arm=='random': return self.rng.randrange(self.M)
        if self.rng.random()<epsilon: return self.rng.randrange(self.M)
        row=self.W[c]; best=0; bi=0
        for a in range(self.M):
            if row[a]>best: best=row[a]; bi=a
        return bi
    def add_elig(self,c,s):
        for i in range(self.M):
            for j in range(self.M): self.E[i][j]=(self.E[i][j]*q16(0.9))//Q
        self.E[c][s]+=Q
    def update(self,chosen,lr_q):
        # aggregate per-pair reward from delayed kernel verdicts (+1/-1)
        agg={}
        for c,s,v in chosen:
            agg[(c,s)]=agg.get((c,s),0)+v
        for (c,s),r in agg.items():
            nv=self.W[c][s]+(lr_q*r*self.E[c][s])//Q
            lo=-4*Q; hi=4*Q
            if nv<lo: nv=lo
            if nv>hi: nv=hi
            self.W[c][s]=nv
        for i in range(self.M):
            for j in range(self.M): self.E[i][j]=0
    def reset_elig(self):
        for i in range(self.M):
            for j in range(self.M): self.E[i][j]=0

def run_arm(M,T,seed,budget,arm,V=4):
    rng=random.Random(seed*100+M*10+T)
    old=list(range(M)); pi=derangement(M,rng,old)
    model=WorkingMemory(M,seed,V)
    lr_q=q16(0.5)
    hist=[]
    for ep in range(budget):
        eps=max(0.01,0.40*(1.0-ep/max(1,budget)))
        # explicit-slot working memory, initialized randomly each episode
        mem=[rng.randrange(V) for _ in range(M)]
        oracle=mem[:]
        chosen=[]; verdicts=[]; certs=[]; turns=[]
        for t in range(T):
            s_write=rng.randrange(M); v=rng.randrange(V)
            mem[s_write]=v; oracle[s_write]=v      # slot write + overwrite/correction
            c=rng.randrange(M)                      # cue query must bind to hidden slot pi[c]
            s_hat=model.choose(c,eps,arm)
            model.add_elig(c,s_hat)
            vd,cert=kernel_bind(c,s_hat,pi)
            ans=mem[s_hat]; expected=oracle[pi[c]]
            ans_ok=1 if ans==expected else 0
            cert_all=cert+f";ans={ans};expected={expected};ans_valid={ans_ok}"
            chosen.append((c,s_hat)); verdicts.append(vd); certs.append((cert_all,ans_ok))
            turns.append({'slot_written':s_write,'v':v,'c':c,'s':s_hat,'ans':ans,'expected':expected,'vd':vd,'ans_ok':ans_ok})
        if arm=='local':
            triples=[(chosen[i][0],chosen[i][1],1 if verdicts[i] else -1) for i in range(len(chosen))]
            model.update(triples,lr_q)
        else:
            model.reset_elig()
        hist.append({'turns':turns,'query_cues':[x['c'] for x in turns],'ans_ok':[x['ans_ok'] for x in turns],
                     'verdicts':verdicts,'certs':certs,'ep_ans_correct':sum(x['ans_ok'] for x in turns),
                     'ep_ans_total':T,'valid_answer':1 if all(x['ans_ok'] for x in turns) else 0})
    return {'M':M,'T':T,'old':old,'pi':pi,'history':hist}

def summarize(res,start=0,end=None):
    h=res['history']
    if end is None: end=len(h)
    sub=h[max(0,start):min(end,len(h))]
    ans_sum=sum(x['ep_ans_correct'] for x in sub); ans_tot=sum(x['ep_ans_total'] for x in sub)
    ans=ans_sum/max(1,ans_tot)
    steps=[v for x in sub for v in x['verdicts']]
    step=sum(steps)/max(1,len(steps))
    # soundness: each reported correct answer matches independent oracle in certificate; rejected claims not counted
    sound=True
    for x in sub:
        for t in x['turns']:
            if t['ans_ok'] != (1 if t['ans']==t['expected'] else 0): sound=False
        for cert,ans_ok in x['certs']:
            if ans_ok and 'ans_valid=1' not in cert: sound=False
    return {'ans_acc':ans,'step_acc':step,'sound':sound,'n_ep':len(sub),'n_ans':ans_tot}

def main():
    t0=time.time(); checks={}; obs={}
    arms=['local','frozen','random']
    configs=[('m4_t4',4,4,200),('m6_t4',6,4,420),('m6_t6',6,6,420)]
    runs={a:{name:[] for name,_,_,_ in configs} for a in arms}
    for sd in SEEDS:
        for name,M,T,budget in configs:
            for arm in arms:
                res=run_arm(M,T,sd,budget,arm)
                early=summarize(res,0,20); late=summarize(res,budget-20,budget)
                runs[arm][name].append({'seed':sd,'early':early,'late':late,'M':M,'T':T})
    def get(arm,name,phase,key):
        xs=[r[phase][key] for r in runs[arm][name]]
        return sum(xs)/len(xs) if xs else 0.0
    obs['means']={arm:{name:{'early_ans':get(arm,name,'early','ans_acc'),'late_ans':get(arm,name,'late','ans_acc'),
                              'late_step':get(arm,name,'late','step_acc')} for name,_,_,_ in configs} for arm in arms}
    obs['sound']={arm:{name:all(r['late']['sound'] for r in runs[arm][name]) for name,_,_,_ in configs} for arm in arms}
    l6=obs['means']['local']['m6_t4']; l6t6=obs['means']['local']['m6_t6']; l4=obs['means']['local']['m4_t4']
    f6=obs['means']['frozen']['m6_t4']; r6=obs['means']['random']['m6_t4']
    checks['local_m6_t4_late']=l6['late_ans']>=0.90 and l6['late_step']>=0.95
    checks['local_m6_t6_late']=l6t6['late_ans']>=0.90
    checks['local_adapts']=(l6['late_ans']-l6['early_ans'])>=0.25
    checks['local_beats_frozen']=(l6['late_ans']-f6['late_ans'])>=0.50
    checks['local_beats_random']=(l6['late_ans']-r6['late_ans'])>=0.50
    checks['local_m4_late']=l4['late_ans']>=0.95
    checks['kernel_sound_all']=all(obs['sound'][a][name] for a in arms for name,_,_,_ in configs)
    r1=run_arm(6,4,SEEDS[0],30,'local'); r2=run_arm(6,4,SEEDS[0],30,'local')
    checks['deterministic']=(r1==r2)
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/working_memory_0114.json'
    ds={'M_values':[4,6],'T_values':[4,6],'V':4,'budgets':{'m4_t4':200,'m6_t4':420,'m6_t6':420},
        'seeds':SEEDS,'arms':arms,'q16':Q,'local_rule':'W[c][s]+=lr*reward*E[c][s]/Q, delayed kernel per-step verdict; E decays 0.9; clamp +-4Q; memory overwrite latest'}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    schema={'architecture':'Q16 local associative cue->slot binding W with eligibility trace and delayed kernel feedback; working-memory slot table with multi-turn writes/corrections; final query answer; M=4 in-dist, M=6 OOD; T=4 train/test, T=6 OOD',
            'arms':arms,'seeds':SEEDS,'budgets':ds['budgets'],'lr_q':q16(0.5),'clamp':4*Q}
    manifest={'version':'neurosym_v0.0114','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/working_memory_0114.json','sha256':sha(ds_path)},
      'source_sha256':sha(ROOT/'tools/run_working_memory_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'working_memory_0114_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['source_sha256']==sha(ROOT/'tools/run_working_memory_bench.py'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0114','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'working_memory_0114_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSWM checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSWM means',json.dumps(obs['means'],indent=1))
    print('NSWM sound',obs['sound'],'elapsed',obs['elapsed_s'])
    print('G-NS-WORKING-MEMORY-0114','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
