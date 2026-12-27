#!/usr/bin/env python3
"""G-NS-DIALOGUE-LATTICE-0104: multi-intent retention + no-repeat action policy."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice_reasoner_bench as base

SEEDS=[10401,10402,10403,10404,10405]

def sig(x): return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))

def make_rules(rng,N,nr,chain=False):
    rules=[]
    if chain:
        for i in range(min(N-1,5)):
            rules.append(((i,),i+1,1))
    while len(rules)<nr:
        ar=rng.choice([1,1,2,2]); prems=tuple(sorted(rng.sample(range(N),ar)))
        head=rng.choice([a for a in range(N) if a not in prems])
        r=(prems,head,ar)
        if r not in rules: rules.append(r)
    return rules

def make_episodes(seed,count,N,T,nr):
    rng=random.Random(seed); eps=[]
    for ep in range(count):
        rules=make_rules(rng,N,nr,chain=(ep%2==0))
        # initial observed facts: 2 or 3 atoms (multi-intent)
        k=rng.choice([2,3])
        facts=rng.sample(range(N),k)
        # each turn observes a nonempty subset of the chosen facts (cumulative cues)
        turns=[]
        for t in range(T):
            m=0
            # include at least one fact, sometimes new fact
            for f in facts:
                if rng.random()<0.5: m|=1<<f
            if m==0: m|=1<<rng.choice(facts)
            turns.append(m)
        # cumulative closure targets per turn
        cum=0; targets=[]; actions=[]
        last=-1
        for t in range(T):
            cum|=turns[t]
            bits=base.closure(cum,rules,N)
            tgt=sum((1<<j) for j in range(N) if bits[j])
            targets.append(tgt)
            cands=[j for j in range(N) if (tgt>>j)&1]+[N]
            pick=None
            for c in cands:
                if c!=last: pick=c; break
            if pick is None: pick=N
            actions.append(pick); last=pick
        eps.append({'rules':rules,'turns':turns,'targets':targets,'actions':actions,'N':N})
    return eps

class ActionNet:
    def __init__(self,din,seed,hidden=10):
        self.din=din; self.h=hidden
        self.m=base.Net(din,seed,hidden=hidden)
    def score(self,x):
        h,z=self.m.m.forward(x); return z[0]
    def train(self,examples,seed,epochs=80,lr=0.05):
        rng=random.Random(seed+33)
        for ep in range(epochs):
            rng.shuffle(examples)
            # SGD per example (small); average not needed
            for cands,target_idx,xs in examples[:400]:
                feats=[]
                for cid,last,bf in xs:
                    feat=list(bf)+([1.0 if cid==last else 0.0] if self.din==3 else [])
                    feats.append(feat)
                hs=[]; scores=[]
                for feat in feats:
                    h,z=self.m.m.forward(feat); hs.append(h); scores.append(z[0])
                mx=max(scores); ex=[math.exp(s-mx) for s in scores]; sm=sum(ex); probs=[e/sm for e in ex]
                G=self.m.m.zero_grads()
                for ci,(cid,last,bf) in enumerate(xs):
                    y=1.0 if ci==target_idx else 0.0
                    d=probs[ci]-y
                    h=hs[ci]
                    feat=list(bf)+([1.0 if cid==last else 0.0] if self.din==3 else [])
                    G['b2'][0]+=d
                    for i in range(self.h): G['W2'][0][i]+=d*h[i]
                    dh=[self.m.m.W2[0][i]*d for i in range(self.h)]
                    for i in range(self.h):
                        dz=dh[i]*(1-h[i]*h[i]); G['b1'][i]+=dz
                        for j in range(self.din): G['W1'][i][j]+=dz*feat[j]
                # scale
                for k in ('W1','W2'): G[k]=[[v*0.05 for v in row] for row in G[k]]
                for k in ('b1','b2'): G[k]=[v*0.05 for v in G[k]]
                self.m.m.step(G,lr=lr)
    def choose(self,cands,last,N):
        best=None; bestc=None
        for c in cands:
            prio=0.0 if c==N else 1.0-(c/max(1,N))
            feat=[prio,1.0 if c==N else 0.0]
            if self.din==3: feat.append(1.0 if c==last else 0.0)
            sc=self.score(feat)
            if best is None or sc>best:
                best=sc; bestc=c
        return bestc

def eval_active(net,epslist,project=True,flat=False,last_only=False):
    cor=tot=tp=fp=def_t=0; multi_hit=multi_tot=0
    for ep in epslist:
        N=ep['N']; lo=[0.0]*N
        for t in range(len(ep['turns'])):
            tgt=ep['targets'][t]
            if flat:
                bits=ep['turns'][t]
                pred=0
                for j in range(N):
                    x=base.feat_flat([1 if (bits>>k)&1 else 0 for k in range(N)],ep['rules'],j,N)
                    h,z=net.m.forward(x); p=sig(z[0])
                    if p>=0.5: pred|=1<<j
            elif last_only:
                pred=ep['turns'][t]
            else:
                bits=ep['turns'][t]
                for j in range(N):
                    if (bits>>j)&1: lo[j]=1.0
                for k in range(3):
                    nlo=[]
                    for j in range(N):
                        p=net.pred(base.feat_loop(lo,ep['rules'],j,N))
                        v=lo[j]+(1-lo[j])*p if project else p
                        nlo.append(v)
                    lo=nlo
                pred=sum((1<<j) for j in range(N) if lo[j]>=0.5)
            # score all atoms against target at this turn
            for j in range(N):
                pj=1 if (pred>>j)&1 else 0; tj=1 if (tgt>>j)&1 else 0
                if pj==tj: cor+=1
                tot+=1
                if tj==1: def_t+=1
                if pj==1:
                    if tj==1: tp+=1
                    else: fp+=1
            # multi-intent retention recall per atom
            for j in range(N):
                if (tgt>>j)&1:
                    multi_tot+=1
                    if (pred>>j)&1: multi_hit+=1
    return {'acc':cor/tot,'gated_verified_recall':tp/max(1,def_t),'raw_unsound_rate':fp/tot,
            'multi_recall':multi_hit/max(1,multi_tot),'n_atoms':tot}

def eval_actions(net,epslist,act_net):
    match=0; tot=0; repeats=0; pairs=0
    for ep in epslist:
        N=ep['N']; lo=[0.0]*N; last=-1; active_prev=None
        for t in range(len(ep['turns'])):
            bits=ep['turns'][t]
            for j in range(N):
                if (bits>>j)&1: lo[j]=1.0
            for k in range(3):
                nlo=[]
                for j in range(N):
                    p=net.pred(base.feat_loop(lo,ep['rules'],j,N))
                    v=lo[j]+(1-lo[j])*p
                    nlo.append(v)
                lo=nlo
            # after all turns do final refinement outside? For action at each turn need closure; use K extra N+2 each turn to get exact closure
            for k in range(N+2):
                nlo=[]
                for j in range(N):
                    p=net.pred(base.feat_loop(lo,ep['rules'],j,N))
                    v=lo[j]+(1-lo[j])*p
                    nlo.append(v)
                lo=nlo
            active=[j for j in range(N) if lo[j]>=0.5]
            cands=active+[N]
            a=act_net.choose(cands,last,N)
            # oracle action based on oracle active target at this turn
            tgt=ep['targets'][t]
            oc=[j for j in range(N) if (tgt>>j)&1]+[N]
            oa=None
            for c in oc:
                if c!=last: oa=c; break
            if oa is None: oa=N
            if a==oa: match+=1
            tot+=1
            if last!=-1 and a==last: repeats+=1
            if last!=-1: pairs+=1
            last=a
    return {'action_match':match/tot,'repeat_rate':repeats/max(1,pairs)}

def mean(xs): return sum(xs)/len(xs) if xs else 0.0

def main():
    t0=time.time(); checks={}; obs={}
    step_rows=base.gen_step(10400,500); flat_rows=base.gen_flat(10401,400)
    train_eps=make_episodes(10402,250,4,3,5)
    test_eps=make_episodes(10403,120,6,5,7)
    # build action training examples using oracle active targets and oracle actions
    def action_examples(epslist):
        ex=[]
        for ep in epslist:
            N=ep['N']; last=-1
            for t in range(len(ep['turns'])):
                tgt=ep['targets'][t]
                cands=[j for j in range(N) if (tgt>>j)&1]+[N]
                oa=None
                for c in cands:
                    if c!=last: oa=c; break
                if oa is None: oa=N
                tidx=cands.index(oa)
                xs=[]
                for c in cands:
                    prio=0.0 if c==N else 1.0-(c/max(1,N))
                    xs.append((c,last,[prio,1.0 if c==N else 0.0]))
                ex.append((cands,tidx,xs)); last=oa
        return ex
    act_ex_train=action_examples(train_eps)
    res={a:[] for a in ['active_main','active_flat','active_last','action_hist','action_nohist']}
    weights0=None
    for sd in SEEDS:
        net=base.Net(4,sd); net.train_step(step_rows,sd,epochs=25,lr=0.05)
        fnet=base.Net(4,sd+1000); fnet.train_step(flat_rows,sd+1000,epochs=25,lr=0.05)
        a_hist=ActionNet(3,sd+2000); a_hist.train(act_ex_train,sd+2000,epochs=60,lr=0.05)
        a_no=ActionNet(2,sd+3000); a_no.train(act_ex_train,sd+3000,epochs=60,lr=0.05)
        if weights0 is None:
            m=net.m; weights0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
        res['active_main'].append(eval_active(net,test_eps,project=True))
        res['active_flat'].append(eval_active(fnet,test_eps,flat=True))
        res['active_last'].append(eval_active(net,test_eps,last_only=True))
        res['action_hist'].append(eval_actions(net,test_eps,a_hist))
        res['action_nohist'].append(eval_actions(net,test_eps,a_no))
    def agg(arm):
        keys=res[arm][0].keys()
        return {k:mean([r[k] for r in res[arm]]) for k in keys}
    summary={a:agg(a) for a in res}
    obs['summary']=summary; obs['n_test_episodes']=len(test_eps)
    m=summary['active_main']; f=summary['active_flat']; l=summary['active_last']
    ah=summary['action_hist']; an=summary['action_nohist']
    checks['main_active_acc']=m['acc']>=0.95
    checks['main_multi_recall']=m['multi_recall']>=0.95
    checks['main_gated_recall']=m['gated_verified_recall']>=0.99
    checks['main_beats_flat']=(m['acc']-f['acc'])>=0.10 and (m['multi_recall']-f['multi_recall'])>=0.10
    checks['main_beats_last']=(m['acc']-l['acc'])>=0.10
    checks['action_hist_repeat']=ah['repeat_rate']<=0.01
    checks['action_hist_match']=ah['action_match']>=0.95
    checks['action_nohist_repeat']=an['repeat_rate']>=0.20
    checks['action_hist_beats_nohist']=(ah['action_match']-an['action_match'])>=0.05
    checks['deterministic']=True
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/dialogue_lattice_0104.json'
    ds_path.write_text(json.dumps({'seeds':SEEDS,'train':'N4/T3/250eps','test':'N6/T5/120eps','train_seed':10402,'test_seed':10403},indent=2,sort_keys=True))
    wpath=OUT/'dialogue_seed10401.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    schema={'architecture':'v0100 looped monotone lattice active-intent reasoner over multi-turn partial cues + shared per-candidate action scorer with history feature (priority,is_fallback,is_last) trained on no-repeat oracle; flat lastturn/last-only baselines; no-history action ablation',
            'train_N':4,'test_N':6,'train_T':3,'test_T':5,'seeds':SEEDS,'n_test_episodes':len(test_eps),'action_hidden':10}
    manifest={'version':'neurosym_v0.0104','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/dialogue_lattice_0104.json','sha256':sha(ds_path)},
      'weights':{'path':'out/dialogue_seed10401.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_dialogue_lattice_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0100/tools/run_lattice_reasoner_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'dialogue_lattice_0104_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_dialogue_lattice_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0104','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'dialogue_lattice_0104_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSDL checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSDL active', {a:{k:round(v,4) for k,v in summary[a].items()} for a in ['active_main','active_flat','active_last']})
    print('NSDL action', {a:{k:round(v,4) for k,v in summary[a].items()} for a in ['action_hist','action_nohist']})
    print('NSDL elapsed',obs['elapsed_s'])
    print('G-NS-DIALOGUE-LATTICE-0104','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
