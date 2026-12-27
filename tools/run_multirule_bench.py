#!/usr/bin/env python3
"""G-NS-MULTIRULE-GATE-0090: rule-conditioned gated relational transition model."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools'))
import run_transfer_bench as tb

TRAIN_RULES=[(0,0,0),(0,0,1),(0,1,0),(1,0,0)]
TEST_RULES=[(1,1,0),(1,0,1),(0,1,1),(1,1,1)]
SEEDS=[9001,9002,9003,9004,9005]
DIMS={'gated':23,'flat':19,'raw':12}

def feat(s,a,rb,d,mode):
    f,t=a
    raw=[0.0]*12
    raw[s[d]]=1; raw[3+f]=1; raw[6+t]=1
    raw[9]=rb[0]; raw[10]=rb[1]; raw[11]=rb[2]
    if mode=='raw': return raw
    on_from=1.0 if s[d]==f else 0.0
    on_to=1.0 if s[d]==t else 0.0
    sf=1.0 if any(s[k]==f for k in range(d)) else 0.0
    st=1.0 if any(s[k]==t for k in range(d)) else 0.0
    top=1.0 if on_from and not sf else 0.0
    adj=1.0 if abs(f-t)==1 else 0.0
    dempty=1.0 if all(s[k]!=t for k in range(len(s))) else 0.0
    x=raw+[on_from,on_to,sf,st,top,adj,dempty]
    if mode=='flat': return x
    gd=1.0 if (rb[0]==0 or st==0.0) else 0.0
    ga=1.0 if (rb[1]==0 or adj==1.0) else 0.0
    ge=1.0 if (rb[2]==0 or dempty==1.0) else 0.0
    gall=gd*ga*ge
    return x+[gd,ga,ge,gall]

def rule_next(s,a,rb):
    f,t=a; top=None
    for d in range(len(s)):
        if s[d]==f: top=d; break
    if top is None: return s
    st=any(s[k]==t for k in range(top))
    sf=any(s[k]==f for k in range(top))
    dempty=all(s[k]!=t for k in range(len(s)))
    legal=(not sf) and ((not rb[0]) or (not st)) and ((not rb[1]) or abs(f-t)==1) and ((not rb[2]) or dempty)
    if not legal: return s
    ns=list(s); ns[top]=t; return tuple(ns)

def train(seed,states,rbs,mode,epochs=40,hidden=24,lr=0.01,bs=64):
    din=DIMS[mode]; m=tb.MLP(din,hidden,3,seed); samples=[]
    for s in states:
        for a in tb.ACTIONS:
            for rb in rbs:
                nxt=rule_next(s,a,rb)
                for d in range(len(s)):
                    samples.append((feat(s,a,rb,d,mode),nxt[d]))
    rng=random.Random(seed+1)
    for ep in range(epochs):
        rng.shuffle(samples)
        for stt in range(0,len(samples),bs):
            batch=samples[stt:stt+bs]; G=m.zero_grads()
            for x,y in batch:
                h,z=m.forward(x); p=tb.softmax(z)
                dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(3)]
                for o in range(3):
                    G['b2'][o]+=dlog[o]
                    for i in range(hidden): G['W2'][o][i]+=dlog[o]*h[i]
                dh=[0.0]*hidden
                for o in range(3):
                    for i in range(hidden): dh[i]+=m.W2[o][i]*dlog[o]
                for i in range(hidden):
                    dz=dh[i]*(1-h[i]*h[i]); G['b1'][i]+=dz
                    for j in range(din): G['W1'][i][j]+=dz*x[j]
            inv=1.0/len(batch)
            for k in ('W1','W2'): G[k]=[[v*inv for v in row] for row in G[k]]
            for k in ('b1','b2'): G[k]=[v*inv for v in G[k]]
            m.step(G,lr=lr)
    return m

def eval_rules(m,states_by_d,mode,test_rules=None):
    res={}
    for rb in (test_rules if test_rules is not None else TEST_RULES):
        per={}
        for disks in [3,4,5]:
            states=states_by_d[disks]; cor=tot=0
            for s in states:
                for a in tb.ACTIONS:
                    tgt=rule_next(s,a,rb)
                    pred=[]
                    for d in range(disks):
                        _,z=m.forward(feat(s,a,rb,d,mode))
                        pred.append(max(range(3),key=lambda k:z[k]))
                    if tuple(pred)==tgt: cor+=1
                    tot+=1
            per[str(disks)]=cor/tot
        res[str(rb)]=per
    return res

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def main():
    t0=time.time(); checks={}; obs={}
    states_by_d={d:tb.get_states(d)[0] for d in [3,4,5]}
    seeds=SEEDS
    runs={'gated':[],'flat':[],'raw':[]}
    per_seed={}
    model_weight0=None
    for sd in seeds:
        for mode in ['gated','flat','raw']:
            m=train(sd,states_by_d[3],TRAIN_RULES,mode)
            r=eval_rules(m,states_by_d,mode)
            # mean across unseen rules per arity
            summ={disk:mean([r[str(rb)][str(disk)] for rb in TEST_RULES]) for disk in [3,4,5]}
            worst5=min(r[str(rb)]['5'] for rb in TEST_RULES)
            runs[mode].append({'per_rule':r,'mean':summ,'worst5':worst5})
            per_seed.setdefault(str(sd),{})[mode]=r
            if mode=='gated' and model_weight0 is None:
                model_weight0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
    def agg(mode):
        return {
          'mean_3d':mean([x['mean'][3] for x in runs[mode]]),
          'mean_4d':mean([x['mean'][4] for x in runs[mode]]),
          'mean_5d':mean([x['mean'][5] for x in runs[mode]]),
          'worst_rule_5d_mean':mean([x['worst5'] for x in runs[mode]]),
          'per_seed_5d':[x['mean'][5] for x in runs[mode]]}
    obs['results']={mode:agg(mode) for mode in ['gated','flat','raw']}
    obs['per_seed']=per_seed
    # gradient check gated MLP
    m=tb.MLP(DIMS['gated'],24,3,1)
    s=states_by_d[3][0]; a=tb.ACTIONS[0]; rb=TRAIN_RULES[0]; d=0
    x=feat(s,a,rb,d,'gated'); y=rule_next(s,a,rb)[d]
    h,z=m.forward(x); p=tb.softmax(z)
    dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(3)]
    dh=[sum(m.W2[o][i]*dlog[o] for o in range(3)) for i in range(24)]
    dz=[dh[i]*(1-h[i]*h[i]) for i in range(24)]
    eps=1e-5; ge=0.0
    for i in range(0,24,5):
        for j in range(0,DIMS['gated'],3):
            old=m.W1[i][j]; m.W1[i][j]=old+eps; h1,z1=m.forward(x); l1=-math.log(tb.softmax(z1)[y]+1e-12)
            m.W1[i][j]=old-eps; h2,z2=m.forward(x); l2=-math.log(tb.softmax(z2)[y]+1e-12)
            m.W1[i][j]=old; num=(l1-l2)/(2*eps); ana=dz[i]*x[j]; ge=max(ge,abs(num-ana))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    # deterministic
    m2=tb.MLP(DIMS['gated'],24,3,1)
    rep1=eval_rules(m2,states_by_d,'gated',test_rules=[TEST_RULES[0]]); rep2=eval_rules(m2,states_by_d,'gated',test_rules=[TEST_RULES[0]])
    checks['deterministic']=rep1==rep2
    g=obs['results']['gated']; f=obs['results']['flat']; rw=obs['results']['raw']
    checks['gated_5d_strong']=g['mean_5d']>=0.95
    checks['gated_worst_rule_strong']=g['worst_rule_5d_mean']>=0.90
    checks['gated_beats_flat']=(g['mean_5d']-f['mean_5d'])>=0.02
    checks['gated_beats_raw']=(g['mean_5d']-rw['mean_5d'])>=0.15
    checks['arity_transfer']=g['mean_4d']>=0.95 and g['mean_5d']>=0.95
    # manifest/dataset
    ds_path=ROOT/'data/multirule_0090.json'
    ds={'train_rules':TRAIN_RULES,'test_rules':TEST_RULES,'rule_bits':['b_dest','b_adj','b_empty'],
        'train_states_3d':len(states_by_d[3]),'eval_states':{str(k):len(v) for k,v in states_by_d.items()},
        'seeds':seeds,'arms':DIMS,
        'rule_semantics':'legal = source_nonempty AND top_of_source AND (!b_dest OR no_smaller_on_dest) AND (!b_adj OR |from-to|=1) AND (!b_empty OR dest_empty); move top disk from->to else unchanged'}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    wpath=OUT/'gated_seed9001.json'; wpath.write_text(json.dumps(model_weight0,separators=(',',':')))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'rule-conditioned precondition-gated relational shared-weight transition MLP: local structural features + rule descriptor bits + composed precondition gates -> per-disk next-peg 3-way softmax; unseen rule combinations and unseen arities',
            'feature_dims':DIMS,'hidden':24,'epochs':40,'train_rules':TRAIN_RULES,'test_rules':TEST_RULES,'seeds':seeds}
    manifest={'version':'neurosym_v0.0090','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/multirule_0090.json','sha256':sha(ds_path),'bytes':ds_path.stat().st_size},
      'weights':{'path':'out/gated_seed9001.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_multirule_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_transfer_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'multirule_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_multirule_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0090','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'multirule_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSMR checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSMR results', {mode:{k:round(v,4) for k,v in obs['results'][mode].items() if k!='per_seed_5d'} for mode in ['gated','flat','raw']})
    print('NSMR gated per_seed_5d',obs['results']['gated']['per_seed_5d'],'elapsed',obs['elapsed_s'],'grad',ge)
    print('G-NS-MULTIRULE-GATE-0090','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
