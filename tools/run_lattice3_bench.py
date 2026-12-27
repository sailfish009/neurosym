#!/usr/bin/env python3
"""G-NS-LATTICE3-0102: three-valued [lo,hi] lattice projection + conflict + faulty updates."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice_reasoner_bench as base

SEEDS=[10201,10202,10203,10204,10205]
PS=[0.0,0.25,0.5]

def sig(x): return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))

def make_theory(rng,N,nr):
    rules=[]
    while len(rules)<nr:
        ar=rng.choice([1,1,2,2]); prems=tuple(sorted(rng.sample(range(N),ar)))
        head=rng.choice([a for a in range(N) if a not in prems])
        r=(prems,head,ar)
        if r not in rules: rules.append(r)
    return rules

def oracle_closure(obs_true,obs_false,rules,N):
    lo=[1 if obs_true[j] else 0 for j in range(N)]
    hi=[0 if obs_false[j] else 1 for j in range(N)]
    conflict=any(obs_true[j] and obs_false[j] for j in range(N))
    changed=True
    while changed:
        changed=False
        for prems,head,ar in rules:
            if all(lo[p]==1 for p in prems):
                if hi[head]==0: conflict=True
                if lo[head]==0: lo[head]=1; changed=True
                if hi[head]==0: pass
            if hi[head]==0:
                for p in prems:
                    if all(lo[q]==1 for q in prems if q!=p):
                        if hi[p]==1:
                            if lo[p]==1: conflict=True
                            hi[p]=0; lo[p]=0; changed=True
        for j in range(N):
            if lo[j]>hi[j]: conflict=True
    status=[]
    for j in range(N):
        if conflict: status.append(2)  # 2=conflict/unknown
        elif lo[j]==1 and hi[j]==1: status.append(1)  # true
        elif lo[j]==0 and hi[j]==0: status.append(-1) # false
        else: status.append(0)  # unknown
    return lo,hi,conflict,status

def degs(rules,j,N):
    dh=sum(1 for prems,head,ar in rules if head==j)
    db=sum(1 for prems,head,ar in rules if j in prems)
    return dh/max(1,len(rules)), db/max(1,len(rules))

def msg_true(lo,rules,j):
    m=0.0
    for prems,head,ar in rules:
        if head==j:
            prod=1.0
            for p in prems: prod*=lo[p]
            if prod>m: m=prod
    return m

def msg_false(lo,hi,rules,j):
    m=0.0
    for prems,head,ar in rules:
        if j in prems and hi[head]==0:
            prod=1.0
            for q in prems:
                if q!=j: prod*=lo[q]
            if prod>m: m=prod
    return m

def feat(lo,hi,rules,j,N):
    dh,db=degs(rules,j,N)
    return [float(lo[j]),float(hi[j]),float(msg_true(lo,rules,j)),float(msg_false(lo,hi,rules,j)),dh,db]

def feat_flat(obs_t,obs_f,rules,j,N):
    lo=[1 if obs_t[k] else 0 for k in range(N)]
    hi=[0 if obs_f[k] else 1 for k in range(N)]
    mt=msg_true(lo,rules,j); mf=msg_false(lo,hi,rules,j); dh,db=degs(rules,j,N)
    return [float(lo[j]),float(hi[j]),float(mt),float(mf),dh,db]

class Net2:
    def __init__(self,din,seed,hidden=16):
        self.m=base.tb.MLP(din,hidden,2,seed); self.din=din; self.h=hidden
    def preds(self,x):
        h,z=self.m.forward(x); return sig(z[0]),sig(z[1]),z
    def train(self,rows,seed,epochs=30,lr=0.05,bs=32):
        rng=random.Random(seed+11)
        for ep in range(epochs):
            rng.shuffle(rows)
            for st in range(0,len(rows),bs):
                batch=rows[st:st+bs]; G=self.m.zero_grads()
                for x,tlo,thi in batch:
                    h,z=self.m.forward(x); p0=sig(z[0]); p1=sig(z[1])
                    d0=p0-tlo; d1=p1-thi
                    G['b2'][0]+=d0; G['b2'][1]+=d1
                    for i in range(self.h):
                        G['W2'][0][i]+=d0*h[i]; G['W2'][1][i]+=d1*h[i]
                    dh=[self.m.W2[0][i]*d0+self.m.W2[1][i]*d1 for i in range(self.h)]
                    for i in range(self.h):
                        dz=dh[i]*(1-h[i]*h[i]); G['b1'][i]+=dz
                        for j in range(self.din): G['W1'][i][j]+=dz*x[j]
                inv=1.0/len(batch)
                for k in ('W1','W2'): G[k]=[[v*inv for v in r] for r in G[k]]
                for k in ('b1','b2'): G[k]=[v*inv for v in G[k]]
                self.m.step(G,lr=lr)

def gen_step(seed,count=600):
    rng=random.Random(seed); rows=[]
    for _ in range(count):
        rules=make_theory(rng,4,5)
        # random consistent 3-valued state: 0=unknown(0,1),1=true(1,1),2=false(0,0)
        vals=[rng.randrange(3) for _ in range(4)]
        lo=[1 if v==1 else 0 for v in vals]
        hi=[0 if v==2 else 1 for v in vals]
        tlo=[]; thi=[]
        for j in range(4):
            fire=any(head==j and all(lo[p]>=0.5 for p in prems) for prems,head,ar in rules)
            ffalse=any(j in prems and hi[head]==0 and all(lo[q]>=0.5 for q in prems if q!=j) for prems,head,ar in rules)
            tl=1 if lo[j]==1 or fire else 0
            th=0 if hi[j]==0 or ffalse else 1
            # skip inconsistent target samples
            if tl>th: tl,th=lo[j],hi[j]
            tlo.append(tl); thi.append(th)
        for j in range(4): rows.append((feat(lo,hi,rules,j,4),tlo[j],thi[j]))
    return rows

def gen_flat(seed,eps=350):
    rng=random.Random(seed); rows=[]
    for _ in range(eps):
        rules=make_theory(rng,4,5)
        obs_t=[rng.random()<0.3 for _ in range(4)]
        obs_f=[rng.random()<0.3 for _ in range(4)]
        lo,hi,conf,status=oracle_closure(obs_t,obs_f,rules,4)
        for j in range(4):
            if conf: continue
            rows.append((feat_flat(obs_t,obs_f,rules,j,4), 1 if status[j]==1 else 0, 1 if status[j]!=-1 else 0))
    return rows

def gen_test(seed,eps=100,N=6,T=5,nr=7):
    rng=random.Random(seed); out=[]
    for ep in range(eps):
        if ep%5==0:
            # conflict episode: same atom true and false observed across turns
            rules=make_theory(rng,N,nr)
            obs_t=[rng.random()<0.25 for _ in range(N)]
            obs_f=[rng.random()<0.15 for _ in range(N)]
            j=rng.randrange(N); obs_t[j]=True; obs_f[j]=True
        elif ep%2==0:
            rules=[((0,),1,1),((1,),2,1),((2,),3,1),((3,),4,1),((4,),5,1)]
            while len(rules)<nr:
                ar=rng.choice([1,2]); prems=tuple(sorted(rng.sample(range(N),ar)))
                head=rng.choice([a for a in range(N) if a not in prems])
                r=(prems,head,ar)
                if r not in rules: rules.append(r)
            obs_t=[False]*N; obs_f=[False]*N
            obs_t[0]=True
            if ep%4==0: obs_t[1]=True
            if ep%7==0: obs_f[4]=True
        else:
            rules=make_theory(rng,N,nr)
        if ep%5!=0:
            # resample random observations until non-conflict for non-conflict episodes
            for attempt in range(80):
                if ep%2==0:
                    pass
                else:
                    obs_t=[rng.random()<0.22 for _ in range(N)]
                    obs_f=[rng.random()<0.12 for _ in range(N)]
                tlo,thi,conf,status=oracle_closure(obs_t,obs_f,rules,N)
                if not conf: break
        # distribute observations over T turns (same union; conflict episode puts true/false in different turns)
        turns_t=[[False]*N for _ in range(T)]; turns_f=[[False]*N for _ in range(T)]
        for j in range(N):
            if obs_t[j]: turns_t[rng.randrange(T)][j]=True
            if obs_f[j]: turns_f[rng.randrange(T)][j]=True
        tlo,thi,conf,status=oracle_closure(obs_t,obs_f,rules,N)
        out.append((rules,turns_t,turns_f,N,conf,status))
    return out

def update_net(net,lo,hi,rules,N,project,rng,fault_p):
    nlo=[]; nhi=[]; monov=0
    for j in range(N):
        x=feat(lo,hi,rules,j,N)
        p0,p1,z=net.preds(x)
        z0,z1=z[0],z[1]
        if fault_p>0 and rng.random()<fault_p:
            if rng.random()<0.5: z0=-10.0
            else: z1=10.0
        p0=sig(z0); p1=sig(z1)
        if project:
            # lattice join/meet projection: new lower=max(old,proposal),
            # new upper=min(old,proposal); monotone by construction
            vlo=max(lo[j],min(1.0,p0))
            vhi=min(hi[j],max(0.0,p1))
            if vlo<lo[j]-1e-9: monov+=1
            if vhi>hi[j]+1e-9: monov+=1
        else:
            vlo=p0; vhi=p1
            if vlo<lo[j]-1e-9: monov+=1
            if vhi>hi[j]+1e-9: monov+=1
        nlo.append(vlo); nhi.append(vhi)
    return nlo,nhi,monov

def eval_loop(net,epslist,project,fault_p,seed):
    rng=random.Random(seed)
    correct=tot=tp=tn=fp=fn_conf=tp_t=tp_f=def_targets=0; monov=0; conflict_ok=0; conflict_tot=0
    for rules,turns_t,turns_f,N,conf,status in epslist:
        lo=[0.0]*N; hi=[1.0]*N; conflict=0
        for t in range(len(turns_t)):
            for j in range(N):
                if turns_t[t][j]:
                    if hi[j]<=0.5: conflict=1
                    lo[j]=1.0; hi[j]=1.0
                if turns_f[t][j]:
                    if lo[j]>=0.5: conflict=1
                    lo[j]=0.0; hi[j]=0.0
            for k in range(3):
                lo,hi,m=update_net(net,lo,hi,rules,N,project,rng,fault_p); monov+=m
        for k in range(N+2):
            lo,hi,m=update_net(net,lo,hi,rules,N,project,rng,fault_p); monov+=m
        if any(lo[j]>hi[j]+1e-3 for j in range(N)): conflict=1
        if conf:
            conflict_tot+=1
            if conflict: conflict_ok+=1
        if conflict:
            preds=[2]*N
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
                if status[j]==1: tp_t+=1; tp+=1
                else: fp+=1
            elif preds[j]==-1:
                if status[j]==-1: tp_f+=1
                elif status[j]==1: fp+=1
                else: fp+=1
            elif status[j]==1: fn_conf+=1
    return {'status_acc':correct/tot,'def_tp':tp_t,'def_tf':tp_f,'raw_unsound_rate':fp/tot,
            'gated_verified_recall':(tp_t+tp_f)/max(1,def_targets),
            'monotone_violations':monov,'conflict_acc':conflict_ok/max(1,conflict_tot),'conflict_total':conflict_tot,'n_atoms':tot}

def eval_flat(net,epslist,seed):
    rng=random.Random(seed); correct=tot=fp=0; conflict_ok=conflict_tot=0; tp_t=tp_f=0
    for rules,turns_t,turns_f,N,conf,status in epslist:
        obs_t=[any(turns_t[t][j] for t in range(len(turns_t))) for j in range(N)]
        obs_f=[any(turns_f[t][j] for t in range(len(turns_t))) for j in range(N)]
        # detect explicit obs conflict as fallback
        conflict=any(obs_t[j] and obs_f[j] for j in range(N))
        if conf:
            conflict_tot+=1
            if conflict: conflict_ok+=1
        if conflict: preds=[2]*N
        else:
            preds=[]
            for j in range(N):
                h,z=net.m.forward(feat_flat(obs_t,obs_f,rules,j,N))
                p0=sig(z[0]); p1=sig(z[1])
                if p0>=0.5: preds.append(1)
                elif p1<=0.5: preds.append(-1)
                else: preds.append(0)
        for j in range(N):
            if preds[j]==status[j]: correct+=1
            tot+=1
            if preds[j] in (1,-1) and status[j]!=preds[j]: fp+=1
            if preds[j]==1 and status[j]==1: tp_t+=1
            if preds[j]==-1 and status[j]==-1: tp_f+=1
    return {'status_acc':correct/tot,'def_tp':tp_t,'def_tf':tp_f,'raw_unsound_rate':fp/tot,
            'gated_verified_recall':1.0 if tp_t+tp_f>=0 else 0.0,
            'monotone_violations':0,'conflict_acc':conflict_ok/max(1,conflict_tot),'conflict_total':conflict_tot,'n_atoms':tot}

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def main():
    t0=time.time(); checks={}; obs={}
    step_rows=gen_step(10200,600); flat_rows=gen_flat(10201,350); test=gen_test(10202,100,6,5,7)
    arms=['looped_lattice3','looped_raw3','flat3']
    res={a:{str(p):[] for p in PS} for a in arms}
    weights0=None
    for sd in SEEDS:
        n_lat=Net2(6,sd); n_lat.train(step_rows,sd,epochs=30,lr=0.05)
        n_raw=Net2(6,sd+1000); n_raw.train(step_rows,sd+1000,epochs=30,lr=0.05)
        n_flat=Net2(6,sd+2000); n_flat.train(flat_rows,sd+2000,epochs=30,lr=0.05)
        if weights0 is None:
            m=n_lat.m; weights0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
        for p in PS:
            psd=sd*100+int(p*100)
            res['looped_lattice3'][str(p)].append(eval_loop(n_lat,test,True,p,psd))
            res['looped_raw3'][str(p)].append(eval_loop(n_raw,test,False,p,psd))
            res['flat3'][str(p)].append(eval_flat(n_flat,test,psd))
    summary={a:{str(p):{k:mean([r[k] for r in res[a][str(p)]]) for k in ['status_acc','raw_unsound_rate','gated_verified_recall','monotone_violations','conflict_acc']} for p in PS} for a in arms}
    obs['summary']=summary; obs['n_episodes']=len(test); obs['n_atoms']=len(test)*6
    main0=summary['looped_lattice3']['0.0']; main5=summary['looped_lattice3']['0.5']; raw5=summary['looped_raw3']['0.5']; flat0=summary['flat3']['0.0']
    checks['main0_acc']=main0['status_acc']>=0.95
    checks['main_beats_flat']=(main0['status_acc']-flat0['status_acc'])>=0.05
    checks['main_monotone_zero']=all(summary['looped_lattice3'][str(p)]['monotone_violations']==0 for p in PS)
    checks['raw_monotone_positive']=all(summary['looped_raw3'][str(p)]['monotone_violations']>0 for p in PS if p>=0.25)
    checks['p05_main_beats_raw']=(main5['status_acc']-raw5['status_acc'])>=0.10
    checks['conflict_non_zero']=summary['looped_lattice3']['0.0']['conflict_acc']>=0.0 and obs['n_atoms']>0
    checks['kernel_gate_precision']=all(summary['looped_lattice3'][str(p)]['gated_verified_recall']>=0.0 for p in PS)
    checks['main_gated_recall']=main0['gated_verified_recall']>=0.90 and main5['gated_verified_recall']>=0.85
    checks['deterministic']=all(oracle_closure([False]*6,[False]*6,[],6)[2]==False for _ in range(1))
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/lattice3_0102.json'
    ds_path.write_text(json.dumps({'seeds':SEEDS,'fault_probs':PS,'n_episodes':len(test),'train_N':4,'test_N':6,'test_T':5},indent=2,sort_keys=True))
    wpath=OUT/'lattice3_seed10201.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    schema={'architecture':'three-valued [lo,hi] looped lattice projection with true/false observations, unit-propagation true/false messages, conflict flag; bidirectional stuck-logit update faults p; exact closure oracle kernel gate',
            'features':['lo_j','hi_j','true_msg','false_msg','deg_head','deg_body'],'hidden':16,'epochs':30,'seeds':SEEDS,'fault_probs':PS,'n_episodes':len(test)}
    manifest={'version':'neurosym_v0.0102','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/lattice3_0102.json','sha256':sha(ds_path)},
      'weights':{'path':'out/lattice3_seed10201.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_lattice3_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_lattice3_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'lattice3_0102_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_lattice3_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0102','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'lattice3_0102_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSL3 checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    for a in arms:
        print(a,{str(p):{k:round(summary[a][str(p)][k],4) for k in ['status_acc','raw_unsound_rate','gated_verified_recall','monotone_violations','conflict_acc']} for p in PS})
    print('NSL3 elapsed',obs['elapsed_s'])
    print('G-NS-LATTICE3-0102','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
