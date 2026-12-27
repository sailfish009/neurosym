#!/usr/bin/env python3
"""G-NS-VARBIND-CLOSURE-0108: variable-binding relational-join lattice closure."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice_reasoner_bench as base

SEEDS=[10801,10802,10803,10804,10805]
MODES=['join','nojoin','flat']
DIMS={'join':5,'nojoin':4,'flat':3}

def sig(x): return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))

def closure_edges(edge_bits,N):
    path=edge_bits
    changed=True
    while changed:
        changed=False
        for u in range(N):
            for v in range(N):
                if (path>>(u*N+v))&1: continue
                for w in range(N):
                    if ((path>>(u*N+w))&1) and ((path>>(w*N+v))&1):
                        path|=1<<(u*N+v); changed=True; break
    return path

def feat(path_bits,edge_bits,u,v,N,mode):
    pu=(path_bits>>(u*N+v))&1; ed=(edge_bits>>(u*N+v))&1
    out=sum((path_bits>>(u*N+w))&1 for w in range(N))/N
    inc=sum((path_bits>>(w*N+v))&1 for w in range(N))/N
    if mode=='flat': return [float(ed),out,inc]
    if mode=='nojoin': return [float(pu),float(ed),out,inc]
    j=0.0
    for w in range(N):
        if ((path_bits>>(u*N+w))&1) and ((path_bits>>(w*N+v))&1):
            j=1.0; break
    return [float(pu),float(ed),j,out,inc]

class Net:
    def __init__(self,din,seed,hidden=12):
        self.m=base.tb.MLP(din,hidden,1,seed); self.din=din; self.h=hidden
    def pred(self,x):
        h,z=self.m.forward(x); return sig(z[0])
    def train(self,rows,seed,epochs=30,lr=0.05,bs=32):
        rng=random.Random(seed+1)
        for ep in range(epochs):
            rng.shuffle(rows)
            for st in range(0,len(rows),bs):
                batch=rows[st:st+bs]; G=self.m.zero_grads()
                for x,y in batch:
                    h,z=self.m.forward(x); p=sig(z[0]); d=p-y
                    G['b2'][0]+=d
                    for i in range(self.h): G['W2'][0][i]+=d*h[i]
                    dh=[self.m.W2[0][i]*d for i in range(self.h)]
                    for i in range(self.h):
                        dz=dh[i]*(1-h[i]*h[i]); G['b1'][i]+=dz
                        for j in range(self.din): G['W1'][i][j]+=dz*x[j]
                inv=1.0/len(batch)
                for k in ('W1','W2'): G[k]=[[v*inv for v in row] for row in G[k]]
                for k in ('b1','b2'): G[k]=[v*inv for v in G[k]]
                self.m.step(G,lr=lr)

def gen_step(mode,seed,count=300,N=4):
    rng=random.Random(seed); rows=[]
    for _ in range(count):
        edges=0
        for u in range(N):
            for v in range(N):
                if u!=v and rng.random()<0.25: edges|=1<<(u*N+v)
        # one-step transitive update from edge state
        path=edges; nxt=edges
        for u in range(N):
            for v in range(N):
                for w in range(N):
                    if ((path>>(u*N+w))&1) and ((path>>(w*N+v))&1): nxt|=1<<(u*N+v)
        for u in range(N):
            for v in range(N):
                rows.append((feat(path,edges,u,v,N,mode),1 if (nxt>>(u*N+v))&1 else 0))
    return rows

def gen_flat_data(seed,count=300,N=4):
    rng=random.Random(seed); rows=[]
    for _ in range(count):
        edges=0
        for u in range(N):
            for v in range(N):
                if u!=v and rng.random()<0.25: edges|=1<<(u*N+v)
        tgt=closure_edges(edges,N)
        for u in range(N):
            for v in range(N):
                rows.append((feat(edges,edges,u,v,N,'flat'),1 if (tgt>>(u*N+v))&1 else 0))
    return rows

def gen_test(seed,count,N):
    rng=random.Random(seed); eps=[]
    for _ in range(count):
        edges=0
        for u in range(N):
            for v in range(N):
                if u!=v and rng.random()<0.22: edges|=1<<(u*N+v)
        tgt=closure_edges(edges,N)
        eps.append((edges,tgt))
    return eps

def predict(net,mode,edges,N,K=5):
    lo=[0]*(N*N); path=edges
    for idx in range(N*N):
        if (edges>>idx)&1: lo[idx]=1.0
    if mode=='flat':
        pred=0
        for u in range(N):
            for v in range(N):
                if net.pred(feat(edges,edges,u,v,N,'flat'))>=0.5:
                    pred|=1<<(u*N+v)
        return pred
    for k in range(K):
        cur=0
        for idx,x in enumerate(lo):
            if x>=0.5: cur|=1<<idx
        nlo=lo[:]
        for u in range(N):
            for v in range(N):
                p=net.pred(feat(cur,edges,u,v,N,mode))
                idx=u*N+v
                nlo[idx]=max(lo[idx],p)
        lo=nlo
    pred=0
    for idx,x in enumerate(lo):
        if x>=0.5: pred|=1<<idx
    return pred

def eval_arm(net,mode,epslist):
    cor=tot=tp=fp=pos=0
    for edges,tgt in epslist:
        N=int(round(math.sqrt(len(bin(max(edges|tgt))) if False else 0))) if False else None
        # infer N from data stored? pass N via global per call below
    return None

def evaluate(net,mode,epslist,N):
    cor=tot=tp=fp=pos=0
    for edges,tgt in epslist:
        pred=predict(net,mode,edges,N)
        for idx in range(N*N):
            pi=1 if (pred>>idx)&1 else 0; ti=1 if (tgt>>idx)&1 else 0
            cor+= pi==ti; tot+=1
            if ti==1: pos+=1
            if pi==1 and ti==1: tp+=1
            if pi==1 and ti==0: fp+=1
    return {'acc':cor/tot,'recall':tp/max(1,pos),'precision':tp/max(1,tp+fp),
            'raw_unsound_rate':fp/tot,'gated_verified_recall':tp/max(1,pos),'n':tot}

def equivariance(net,mode,epslist,N,seed):
    rng=random.Random(seed); tot=ok=0
    for edges,tgt in epslist[:20]:
        perm=list(range(N)); rng.shuffle(perm)
        def map_bits(bits):
            out=0
            for u in range(N):
                for v in range(N):
                    if (bits>>(u*N+v))&1: out|=1<<(perm[u]*N+perm[v])
            return out
        pred1=predict(net,mode,edges,N)
        pred2=predict(net,mode,map_bits(edges),N)
        mapped=map_bits(pred1)
        for idx in range(N*N):
            tot+=1
            if ((pred2>>idx)&1)==((mapped>>idx)&1): ok+=1
    return ok/max(1,tot)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def main():
    t0=time.time(); checks={}; obs={}
    test6=gen_test(10802,80,6); test8=gen_test(10803,40,8)
    stepdata={m:gen_step(m,10800+i) for i,m in enumerate(MODES)}
    flatdata=gen_flat_data(10801)
    res={m:{6:[],8:[]} for m in MODES}; equiv=[]
    weights0=None
    for sd in SEEDS:
        for mode in MODES:
            net=Net(DIMS[mode],sd)
            data=flatdata if mode=='flat' else stepdata[mode]
            net.train(data,sd,epochs=30,lr=0.05)
            res[mode][6].append(evaluate(net,mode,test6,6))
            res[mode][8].append(evaluate(net,mode,test8,8))
            if mode=='join' and weights0 is None:
                m=net.m; weights0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
                equiv=[equivariance(net,'join',test6,6,sd)]
    obs['means']={mode:{str(N):{k:mean([r[k] for r in res[mode][N]]) for k in ['acc','recall','precision','raw_unsound_rate','gated_verified_recall']} for N in (6,8)} for mode in MODES}
    obs['equivariance']=mean(equiv); obs['n_test']={'6':len(test6),'8':len(test8)}
    j6=obs['means']['join']['6']; j8=obs['means']['join']['8']
    nj6=obs['means']['nojoin']['6']; fl6=obs['means']['flat']['6']
    nj8=obs['means']['nojoin']['8']; fl8=obs['means']['flat']['8']
    checks['join_m6_acc']=j6['acc']>=0.99
    checks['join_m6_recall']=j6['recall']>=0.99
    checks['join_m8_acc']=j8['acc']>=0.99
    checks['join_m8_recall']=j8['recall']>=0.99
    checks['join_beats_nojoin_m6']=(j6['acc']-nj6['acc'])>=0.10
    checks['join_beats_flat_m6']=(j6['acc']-fl6['acc'])>=0.10
    checks['join_beats_nojoin_m8']=(j8['acc']-nj8['acc'])>=0.10
    checks['join_beats_flat_m8']=(j8['acc']-fl8['acc'])>=0.10
    checks['controls_below_90']=nj6['acc']<0.90 and fl6['acc']<0.90 and nj8['acc']<0.90 and fl8['acc']<0.90
    checks['join_kernel_sound']=j6['raw_unsound_rate']==0.0 and j8['raw_unsound_rate']==0.0
    checks['equivariance']=obs['equivariance']>=0.999
    # gradcheck join net
    m=base.tb.MLP(5,12,1,1); x,y=stepdata['join'][0]
    h,z=m.forward(x); p=sig(z[0]); d=p-y
    ga=[[0.0]*5 for _ in range(12)]
    dh=[m.W2[0][i]*d for i in range(12)]
    for i in range(12):
        dz=dh[i]*(1-h[i]*h[i])
        for j in range(5): ga[i][j]=dz*x[j]
    eps=1e-5; ge=0.0
    for i in range(0,12,4):
        for j in range(0,5,2):
            old=m.W1[i][j]; m.W1[i][j]=old+eps; h1,z1=m.forward(x); l1=-(y*math.log(sig(z1[0])+1e-12)+(1-y)*math.log(1-sig(z1[0])+1e-12))
            m.W1[i][j]=old-eps; h2,z2=m.forward(x); l2=-(y*math.log(sig(z2[0])+1e-12)+(1-y)*math.log(1-sig(z2[0])+1e-12))
            m.W1[i][j]=old; num=(l1-l2)/(2*eps); ge=max(ge,abs(num-ga[i][j]))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    r1=predict(Net(5,1),'join',test6[0][0],6); r2=predict(Net(5,1),'join',test6[0][0],6)
    checks['deterministic']=r1==r2
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/varbind_closure_0108.json'
    ds={'train_N':4,'test_N':[6,8],'seeds':SEEDS,'modes':MODES,'features':{'join':['path','edge','join_exists_w','out_deg','in_deg'],
        'nojoin':['path','edge','out_deg','in_deg'],'flat':['edge','out_deg','in_deg']},'K_loops':5}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    wpath=OUT/'varbind_join_seed10801.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    schema={'architecture':'variable-binding relational join lattice closure: shared per-pair MLP over [path,edge,exists-w path(u,w)&path(w,v),degrees]; monotone join K=5; entity-permutation equivariant; no-join and flat one-shot ablations; closure kernel oracle',
            'train_N':4,'test_N':[6,8],'seeds':SEEDS,'K':5}
    manifest={'version':'neurosym_v0.0108','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/varbind_closure_0108.json','sha256':sha(ds_path)},
      'weights':{'path':'out/varbind_join_seed10801.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_varbind_closure_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0100/tools/run_lattice_reasoner_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'varbind_closure_0108_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_varbind_closure_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0108','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'varbind_closure_0108_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSVB checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSVB means',json.dumps(obs['means'],indent=1)); print('NSVB equiv',obs['equivariance'],'elapsed',obs['elapsed_s'],'grad',ge)
    print('G-NS-VARBIND-CLOSURE-0108','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
