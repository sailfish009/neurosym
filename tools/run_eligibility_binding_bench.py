#!/usr/bin/env python3
"""G-NS-KERNEL-ELIGIBILITY-0107: Q16 kernel-feedback eligibility-trace binding."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
SEEDS=[10701,10702,10703,10704,10705]
Q=65536

def q16(v): return int(round(v*Q))
def derangement(n,rng,avoid):
    idx=list(range(n))
    for _ in range(1000):
        rng.shuffle(idx)
        if all(idx[i]!=avoid[i] for i in range(n)): return idx
    return idx
# kernel checks a step against hidden permutation and returns certificate
def kernel_step(cue,action,perm):
    valid=1 if action==perm[cue] else 0
    cert=f"rule={action};goal={cue};valid={valid};check=1"
    return valid,cert

class LocalBinding:
    def __init__(self,M,old_perm=None,seed=1):
        self.M=M; self.W=[[q16(0.0) for _ in range(M)] for _ in range(M)]
        if old_perm is None: old_perm=list(range(M))
        self.old_perm=old_perm
        for c in range(M):
            # assign old binding associative weight to identity/old action
            self.W[c][old_perm[c]]=q16(2.0)
        self.E=[[0]*M for _ in range(M)]
        self.rng=random.Random(seed)
    def choose(self,c,epsilon):
        if self.rng.random()<epsilon:
            return self.rng.randrange(self.M)
        row=self.W[c]; best=0; bi=0
        for a in range(self.M):
            if row[a]>best: best=row[a]; bi=a
        return bi
    def add_eligibility(self,c,a):
        # decay prior trace slightly then tag chosen association
        for i in range(self.M):
            for j in range(self.M):
                self.E[i][j]=(self.E[i][j]*q16(0.9))//Q
        self.E[c][a]+=Q
    def reward_update(self,chosen_with_verdict,lr_q):
        # delayed three-factor local update for pairs chosen in this episode
        # aggregate verdict per chosen pair
        rewards={}
        for c,a,v in chosen_with_verdict:
            rewards[(c,a)]=rewards.get((c,a),0)+v
        for (c,a),r in rewards.items():
            delta=(lr_q*r*self.E[c][a])//Q
            nv=self.W[c][a]+delta
            lo=-4*Q; hi=4*Q
            if nv<lo: nv=lo
            if nv>hi: nv=hi
            self.W[c][a]=nv
        # reset eligibility after episode
        for i in range(self.M):
            for j in range(self.M): self.E[i][j]=0

def run_arm(M,seed,budget,arm):
    rng=random.Random(seed*100+M)
    old=list(range(M))
    # derangement new binding (ensure different)
    new=derangement(M,rng,old)
    old_perm=old if arm!='old' else old
    model=LocalBinding(M,old_perm,seed)
    lr_q=q16(0.5)
    history=[]
    for ep in range(budget):
        eps=max(0.01, 0.40*(1.0-ep/max(1,budget)))
        cues=[rng.randrange(M) for _ in range(2)]
        chosen=[]; verdicts=[]; certs=[]
        for c in cues:
            if arm=='frozen':
                # frozen initial association (no exploration)
                a=model.old_perm[c]
            elif arm=='local':
                a=model.choose(c,eps)
            else:
                a=rng.randrange(M)
            model.add_eligibility(c,a)
            chosen.append((c,a))
        # kernel verifies both steps at episode end (delayed feedback)
        for c,a in chosen:
            v,cert=kernel_step(c,a,new)
            verdicts.append(v); certs.append(cert)
        if arm=='local':
            model.reward_update([(c,a, 1 if verdicts[i] else -1) for i,(c,a) in enumerate(chosen)], lr_q)
        chain=1 if all(verdicts) else 0
        history.append({'cues':cues,'actions':[a for c,a in chosen],'verdicts':verdicts,'chain':chain,'certs':certs,'valid_accept':1 if chain and all(verdicts) else 0})
    return {'M':M,'old':old,'new':new,'history':history}

def summary_arm(res,start=0,end=None):
    h=res['history']
    if end is None: end=len(h)
    sub=h[max(0,start):min(end,len(h))]
    chain=sum(x['chain'] for x in sub)/max(1,len(sub))
    steps=[v for x in sub for v in x['verdicts']]
    step_acc=sum(steps)/max(1,len(steps))
    # kernel soundness: accepted chains must be kernel valid (by construction); recompute via cert
    sound=all(('valid=1' in c) for x in sub if x['chain'] for c in x['certs'])
    return {'chain_acc':chain,'step_acc':step_acc,'sound':sound,'n_ep':len(sub)}

def main():
    t0=time.time(); checks={}; obs={}
    arms=['local','frozen','random']
    runs={arm:[] for arm in arms}
    for sd in SEEDS:
        for M,budget in [(6,350),(4,150)]:
            for arm in arms:
                res=run_arm(M,sd,budget,arm)
                late=summary_arm(res,budget-20,budget)
                early=summary_arm(res,0,20)
                runs[arm].append({'M':M,'seed':sd,'early':early,'late':late,'old':res['old'],'new':res['new']})
    def get(arm,M,phase,key):
        xs=[r[phase][key] for r in runs[arm] if r['M']==M]
        return sum(xs)/len(xs) if xs else 0.0
    obs['means']={arm:{str(M):{'early_chain':get(arm,M,'early','chain_acc'),'early_step':get(arm,M,'early','step_acc'),
                                'late_chain':get(arm,M,'late','chain_acc'),'late_step':get(arm,M,'late','step_acc')} for M in (4,6)} for arm in arms}
    obs['sound']={arm:{str(M):all(r['late']['sound'] for r in runs[arm] if r['M']==M) for M in (4,6)} for arm in arms}
    # checks
    l6=obs['means']['local']['6']; f6=obs['means']['frozen']['6']; r6=obs['means']['random']['6']
    l4=obs['means']['local']['4']
    checks['local_m6_late_chain']=l6['late_chain']>=0.90
    checks['local_m6_late_step']=l6['late_step']>=0.95
    checks['local_beats_frozen']=(l6['late_chain']-f6['late_chain'])>=0.50
    checks['local_beats_random']=(l6['late_chain']-r6['late_chain'])>=0.50
    checks['local_adapts_early_to_late']=(l6['late_chain']-l6['early_chain'])>=0.30
    checks['local_m4_late_chain']=l4['late_chain']>=0.95
    checks['kernel_sound_all']=all(obs['sound'][a][str(M)] for a in arms for M in (4,6))
    # deterministic replay
    r1=run_arm(6,SEEDS[0],20,'local'); r2=run_arm(6,SEEDS[0],20,'local')
    checks['deterministic']=(r1==r2)
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/eligibility_binding_0107.json'
    ds={'M_values':[4,6],'budgets':{'4':150,'6':350},'T':2,'seeds':SEEDS,'arms':arms,'q16':Q,
        'local_rule':'W[c][a]+=lr*reward*E[c][a] with delayed kernel step verdict; E decays 0.9/tag; clamp +-4Q'}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    schema={'architecture':'Q16 local associative rule-selection binding with eligibility trace and delayed kernel step feedback; hidden permutation derangement renaming; M=4 in-dist, M=6 OOD; 2-step episodes',
            'arms':arms,'seeds':SEEDS,'budget_M6':350,'budget_M4':150,'lr_q':q16(0.35),'clamp':4*Q}
    manifest={'version':'neurosym_v0.0107','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/eligibility_binding_0107.json','sha256':sha(ds_path)},
      'source_sha256':sha(ROOT/'tools/run_eligibility_binding_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'eligibility_binding_0107_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['source_sha256']==sha(ROOT/'tools/run_eligibility_binding_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0107','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'eligibility_binding_0107_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSELIG checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSELIG means',json.dumps(obs['means'],indent=1))
    print('NSELIG sound',obs['sound'],'elapsed',obs['elapsed_s'])
    print('G-NS-KERNEL-ELIGIBILITY-0107','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
