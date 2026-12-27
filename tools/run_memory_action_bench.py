#!/usr/bin/env python3
"""G-NS-MEMORY-ACTION-0115: Q16 working-memory slot binding + Q16 no-repeat action head."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
SEEDS=[11501,11502,11503,11504,11505]; Q=65536
AW_PATH=Path('/research/neurosym_v0.0106/data/action_seed10401.json')
def q16(v): return int(round(v*Q))
def qmul(a,b):
    x=a*b
    return (x+32768)//Q if x>=0 else -((-x+32768)//Q)
def derangement(n,rng,avoid):
    idx=list(range(n))
    for _ in range(1000):
        rng.shuffle(idx)
        if all(idx[i]!=avoid[i] for i in range(n)): return idx
    return idx
def make_luts():
    tanh=[q16(math.tanh(-4+i/128)) for i in range(1025)]
    sig=[q16(1/(1+math.exp(-(-8+i/64)))) for i in range(1025)]
    return tanh,sig
TANH,SIG=make_luts()
AW=json.loads(AW_PATH.read_text())
A1=[[q16(v) for v in r] for r in AW['W1']]; Ab1=[q16(v) for v in AW['b1']]
A2=[[q16(v) for v in r] for r in AW['W2']]; Ab2=[q16(v) for v in AW['b2']]
def act_score_q16(cand,N,last):
    prio=0 if cand==N else Q-((cand*Q)//N)
    x=[prio, Q if cand==N else 0, Q if cand==last else 0]
    h=[]
    for i in range(len(A1)):
        z=Ab1[i]
        for k in range(3): z+=qmul(A1[i][k],x[k])
        v=max(-4*Q,min(4*Q,z)); h.append(TANH[(v+4*Q)//512])
    z=Ab2[0]
    for i in range(10): z+=qmul(A2[0][i],h[i])
    return z
def choose_action(R,last,ignore_history=False):
    best=-999999999; bid=0
    for cand in range(R):
        sc=act_score_q16(cand,R,(last if not ignore_history else -1))
        if sc>best: best=sc; bid=cand
    return bid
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
        agg={}
        for c,s,v in chosen: agg[(c,s)]=agg.get((c,s),0)+v
        for (c,s),r in agg.items():
            nv=self.W[c][s]+(lr_q*r*self.E[c][s])//Q
            nv=max(-4*Q,min(4*Q,nv)); self.W[c][s]=nv
        for i in range(self.M):
            for j in range(self.M): self.E[i][j]=0
    def reset_elig(self):
        for i in range(self.M):
            for j in range(self.M): self.E[i][j]=0

def run_arm(M,T,seed,budget,arm,V=4,R=4):
    rng=random.Random(seed*100+M*10+T)
    old=list(range(M)); pi=derangement(M,rng,old)
    model=WorkingMemory(M,seed,V)
    lr_q=q16(0.5)
    hist=[]
    for ep in range(budget):
        eps=max(0.01,0.40*(1.0-ep/max(1,budget)))
        mem=[rng.randrange(V) for _ in range(M)]; oracle=mem[:]
        chosen=[]; verdicts=[]; certs=[]; turns=[]
        last_var=-1
        for t in range(T):
            s_write=rng.randrange(M); v=rng.randrange(V)
            mem[s_write]=v; oracle[s_write]=v
            c=rng.randrange(M)
            s_hat=model.choose(c,eps,arm)
            model.add_elig(c,s_hat)
            vd,cert=kernel_bind(c,s_hat,pi)
            ans=mem[s_hat]; expected=oracle[pi[c]]; ans_ok=1 if ans==expected else 0
            # response action head
            if arm=='no_history_action': var=choose_action(R,last_var,ignore_history=True)
            else: var=choose_action(R,last_var,ignore_history=False)
            var_ok=1 if (last_var==-1 or var!=last_var) else 0
            accepted=1 if (ans_ok and var_ok) else 0
            cert_all=cert+f";ans={ans};expected={expected};ans_valid={ans_ok};variant={var};last={last_var};var_ok={var_ok};accepted={accepted}"
            chosen.append((c,s_hat)); verdicts.append(vd); certs.append((cert_all,ans_ok,var_ok))
            turns.append({'slot_written':s_write,'v':v,'c':c,'s':s_hat,'ans':ans,'expected':expected,'vd':vd,'ans_ok':ans_ok,
                          'variant':var,'last_variant':last_var,'var_ok':var_ok,'accepted':accepted})
            last_var=var
        if arm in ('local','no_history_action'):
            triples=[(chosen[i][0],chosen[i][1],1 if verdicts[i] else -1) for i in range(len(chosen))]
            model.update(triples,lr_q)
        else:
            model.reset_elig()
        hist.append({'turns':turns,'ans_ok':[x['ans_ok'] for x in turns],'var_ok':[x['var_ok'] for x in turns],
                     'accepted':[x['accepted'] for x in turns],'verdicts':verdicts,'certs':certs,
                     'ep_ans_correct':sum(x['ans_ok'] for x in turns),'ep_var_ok':sum(x['var_ok'] for x in turns[1:]),
                     'ep_accepted':sum(x['accepted'] for x in turns),'ep_ans_total':T,'ep_pairs':T-1})
    return {'M':M,'T':T,'old':old,'pi':pi,'history':hist}

def summarize(res,start=0,end=None):
    h=res['history']
    if end is None: end=len(h)
    sub=h[max(0,start):min(end,len(h))]
    ans_sum=sum(x['ep_ans_correct'] for x in sub); ans_tot=sum(x['ep_ans_total'] for x in sub)
    var_ok=sum(x['ep_var_ok'] for x in sub); pairs=sum(x['ep_pairs'] for x in sub)
    accepted=sum(x['ep_accepted'] for x in sub)
    rep=pairs-var_ok
    steps=[v for x in sub for v in x['verdicts']]
    sound=True
    for x in sub:
        for t in x['turns']:
            if t['ans_ok'] != (1 if t['ans']==t['expected'] else 0): sound=False
            if t['var_ok'] != (1 if (t['last_variant']==-1 or t['variant']!=t['last_variant']) else 0): sound=False
            if t['accepted'] != (1 if (t['ans_ok'] and t['var_ok']) else 0): sound=False
        for cert,c_ans,c_var in x['certs']:
            if c_ans and 'ans_valid=1' not in cert: sound=False
            if c_var and 'var_ok=1' not in cert: sound=False
    return {'ans_acc':ans_sum/max(1,ans_tot),'step_acc':sum(steps)/max(1,len(steps)),
            'var_ok_rate':var_ok/max(1,pairs),'repeat_rate':rep/max(1,pairs),
            'accepted_rate':accepted/max(1,ans_tot),'sound':sound,'n_ep':len(sub)}

def main():
    t0=time.time(); checks={}; obs={}
    arms=['local','frozen','random','no_history_action']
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
    keys=['ans_acc','step_acc','var_ok_rate','repeat_rate','accepted_rate']
    obs['means']={arm:{name:{k:{ph:get(arm,name,ph,k) for ph in ('early','late')} for k in keys} for name,_,_,_ in configs} for arm in arms}
    obs['sound']={arm:{name:all(r['late']['sound'] for r in runs[arm][name]) for name,_,_,_ in configs} for arm in arms}
    l6=obs['means']['local']['m6_t4']; l6t6=obs['means']['local']['m6_t6']; l4=obs['means']['local']['m4_t4']
    f6=obs['means']['frozen']['m6_t4']; r6=obs['means']['random']['m6_t4']
    nh6=obs['means']['no_history_action']['m6_t4']
    checks['local_m6_t4']=l6['ans_acc']['late']>=0.90 and l6['step_acc']['late']>=0.95
    checks['local_m6_t6']=l6t6['ans_acc']['late']>=0.90
    checks['local_beats_frozen']=(l6['ans_acc']['late']-f6['ans_acc']['late'])>=0.50
    checks['local_beats_random']=(l6['ans_acc']['late']-r6['ans_acc']['late'])>=0.50
    checks['local_action']=l6['var_ok_rate']['late']>=0.95 and l6['repeat_rate']['late']<=0.01
    checks['no_history_repeats']=nh6['repeat_rate']['late']>=0.50 and (l6['var_ok_rate']['late']-nh6['var_ok_rate']['late'])>=0.50
    checks['local_accepted']=l6['accepted_rate']['late']>=0.90 and l6t6['accepted_rate']['late']>=0.90
    checks['local_m4']=l4['ans_acc']['late']>=0.95
    checks['kernel_sound_all']=all(obs['sound'][a][name] for a in arms for name,_,_,_ in configs)
    r1=run_arm(6,4,SEEDS[0],30,'local'); r2=run_arm(6,4,SEEDS[0],30,'local')
    checks['deterministic']=(r1==r2)
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/working_memory_action_0115.json'
    ds={'M_values':[4,6],'T_values':[4,6],'V':4,'R':4,'budgets':{'m4_t4':200,'m6_t4':420,'m6_t6':420},
        'seeds':SEEDS,'arms':arms,'q16':Q,'action_weights':'neurosym_v0.0106/data/action_seed10401.json',
        'accepted_rule':'answer==oracle AND variant!=previous variant (within episode)'}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    schema={'architecture':'Q16 local working-memory cue->slot binding with eligibility trace + Q16 3->10 tanh->1 action head (priority/is_fallback/is_last) choosing R=4 response variants; accepted iff correct value and no-repeat within episode; M=4/6, T=4/6, arms local/frozen/random/no_history_action',
            'arms':arms,'seeds':SEEDS,'budgets':ds['budgets'],'action_source':str(AW_PATH)}
    manifest={'version':'neurosym_v0.0115','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/working_memory_action_0115.json','sha256':sha(ds_path)},
      'action_weights_source':{'path':'neurosym_v0.0106/data/action_seed10401.json','sha256':sha(AW_PATH)},
      'source_sha256':sha(ROOT/'tools/run_memory_action_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0114/tools/run_working_memory_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'working_memory_action_0115_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['source_sha256']==sha(ROOT/'tools/run_memory_action_bench.py'),manifest['action_weights_source']['sha256']==sha(AW_PATH),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0115','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'working_memory_action_0115_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSMA checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSMA means',json.dumps(obs['means'],indent=1))
    print('NSMA sound',obs['sound'],'elapsed',obs['elapsed_s'])
    print('G-NS-MEMORY-ACTION-0115','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
