#!/usr/bin/env python3
"""G-NS-COMMON-JOIN-0110: learned relational join gate + lattice closure."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice_reasoner_bench as base
SEEDS=[11001,11002,11003,11004,11005]
MODES=['learned_join','nojoin','flat']
DIMS={'learned_join':4,'nojoin':3,'flat':3}

def sig(x): return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
def tanh(x): return math.tanh(x)

class JoinGate:
    def __init__(self,seed=10900,H=8):
        rng=random.Random(seed); self.H=H
        self.W1=[[rng.gauss(0,0.7),rng.gauss(0,0.7)] for _ in range(H)]
        self.b1=[0.0]*H; self.w2=[rng.gauss(0,0.7) for _ in range(H)]; self.b2=0.0
        self.t=0
    def forward(self,p,q):
        h=[tanh(self.W1[i][0]*p+self.W1[i][1]*q+self.b1[i]) for i in range(self.H)]
        z=sum(self.w2[i]*h[i] for i in range(self.H))+self.b2
        return h,sig(z)
    def step_sgd(self,grads,lr=0.05):
        # simple momentum-free local SGD per small batch
        for i in range(self.H):
            self.W1[i][0]-=lr*grads['W1'][i][0]; self.W1[i][1]-=lr*grads['W1'][i][1]
            self.b1[i]-=lr*grads['b1'][i]; self.w2[i]-=lr*grads['w2'][i]
        self.b2-=lr*grads['b2']
    def train(self,epochs=200,lr=0.1):
        combos=[(0.0,0.0,0.0),(0.0,1.0,0.0),(1.0,0.0,0.0),(1.0,1.0,1.0)]
        for ep in range(epochs):
            g={'W1':[[0.0,0.0] for _ in range(self.H)],'b1':[0.0]*self.H,'w2':[0.0]*self.H,'b2':0.0}
            for p,q,y in combos:
                h,out=self.forward(p,q); d=out-y
                g['b2']+=d
                for i in range(self.H):
                    g['w2'][i]+=d*h[i]
                    dz=d*self.w2[i]*(1-h[i]*h[i])
                    g['W1'][i][0]+=dz*p; g['W1'][i][1]+=dz*q; g['b1'][i]+=dz
            inv=1.0/len(combos)
            for k in g:
                if k=='W1': g[k]=[[v*inv for v in row] for row in g[k]]
                elif k=='b2': g[k]*=inv
                else: g[k]=[v*inv for v in g[k]]
            self.step_sgd(g,lr)
    def truth_table_acc(self):
        combos=[(0.0,0.0,0.0),(0.0,1.0,0.0),(1.0,0.0,0.0),(1.0,1.0,1.0)]
        ok=0
        for p,q,y in combos:
            _,o=self.forward(p,q); ok+=1 if (o>=0.5)==bool(y) else 0
        return ok/len(combos)

def closure_common(edges_bits,N):
    P=edges_bits; it=0
    while True:
        it+=1; add=0
        for u in range(N):
            for v in range(N):
                if (P>>(u*N+v))&1: continue
                for w in range(N):
                    if ((P>>(u*N+w))&1) and ((P>>(v*N+w))&1):
                        add|=1<<(u*N+v); break
        if not add: break
        P|=add
        if it>20: break
    return P

def join_score(jg,P,u,v,N):
    m=0.0
    for w in range(N):
        p=float((P>>(u*N+w))&1); q=float((P>>(v*N+w))&1)
        _,o=jg.forward(p,q)
        if o>m: m=o
    return m

def feat(jg,P,edges,u,v,N,mode):
    pu=float((P>>(u*N+v))&1); ed=float((edges>>(u*N+v))&1)
    outu=sum((P>>(u*N+w))&1 for w in range(N))/N
    outv=sum((P>>(v*N+w))&1 for w in range(N))/N
    if mode=='flat': return [ed,outu,outv]
    if mode=='nojoin': return [pu,outu,outv]
    return [pu,join_score(jg,P,u,v,N),outu,outv]

class Net:
    def __init__(self,din,seed,hidden=12):
        self.m=base.tb.MLP(din,hidden,1,seed); self.din=din; self.h=hidden
    def pred(self,x): return sig(self.m.forward(x)[1][0])
    def train(self,rows,seed,epochs=30,lr=0.05,bs=32):
        rng=random.Random(seed+1)
        for ep in range(epochs):
            rng.shuffle(rows)
            for st in range(0,len(rows),bs):
                batch=rows[st:st+bs]; G=self.m.zero_grads()
                for x,y in batch:
                    h,z=self.m.forward(x); d=sig(z[0])-y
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

def gen_test(seed,count,N,p=0.12):
    rng=random.Random(seed); eps=[]
    for _ in range(count):
        edges=0
        for u in range(N):
            for v in range(N):
                if u!=v and rng.random()<p: edges|=1<<(u*N+v)
        tgt=closure_common(edges,N); eps.append((edges,tgt))
    return eps

def gen_step(jg,mode,seed,count=300,N=4):
    rng=random.Random(seed); rows=[]
    for _ in range(count):
        edges=0; P=0
        for u in range(N):
            for v in range(N):
                if u!=v and rng.random()<0.22: edges|=1<<(u*N+v)
                if u!=v and rng.random()<0.22: P|=1<<(u*N+v)
        tgt=P|0
        for u in range(N):
            for v in range(N):
                if (P>>(u*N+v))&1: continue
                for w in range(N):
                    if ((P>>(u*N+w))&1) and ((P>>(v*N+w))&1):
                        tgt|=1<<(u*N+v); break
        for u in range(N):
            for v in range(N):
                rows.append((feat(jg,P,edges,u,v,N,mode),1 if (tgt>>(u*N+v))&1 else 0))
    return rows

def gen_flat(seed,count=300,N=4):
    rng=random.Random(seed); rows=[]
    for _ in range(count):
        edges=0
        for u in range(N):
            for v in range(N):
                if u!=v and rng.random()<0.22: edges|=1<<(u*N+v)
        tgt=closure_common(edges,N)
        for u in range(N):
            for v in range(N):
                rows.append((feat(None,edges,edges,u,v,N,'flat'),1 if (tgt>>(u*N+v))&1 else 0))
    return rows

def predict(jg,net,mode,edges,N,K=5):
    lo=[0.0]*(N*N)
    for idx in range(N*N):
        if (edges>>idx)&1: lo[idx]=1.0
    if mode=='flat':
        pred=0
        for u in range(N):
            for v in range(N):
                if net.pred(feat(jg,edges,edges,u,v,N,'flat'))>=0.5: pred|=1<<(u*N+v)
        return pred
    for k in range(K):
        cur=0
        for idx,x in enumerate(lo):
            if x>=0.5: cur|=1<<idx
        nlo=lo[:]
        for u in range(N):
            for v in range(N):
                p=net.pred(feat(jg,cur,edges,u,v,N,mode)); idx=u*N+v
                nlo[idx]=max(lo[idx],p)
        lo=nlo
    return sum(1<<idx for idx,x in enumerate(lo) if x>=0.5)

def evaluate(jg,net,mode,epslist,N):
    cor=tot=tp=fp=pos=0
    for edges,tgt in epslist:
        pred=predict(jg,net,mode,edges,N)
        for idx in range(N*N):
            pi=1 if (pred>>idx)&1 else 0; ti=1 if (tgt>>idx)&1 else 0
            cor+=pi==ti; tot+=1
            if ti==1: pos+=1
            if pi==1 and ti==1: tp+=1
            if pi==1 and ti==0: fp+=1
    return {'acc':cor/tot,'recall':tp/max(1,pos),'precision':tp/max(1,tp+fp),
            'raw_unsound_rate':fp/tot,'gated_verified_recall':tp/max(1,pos)}

def equivariance(jg,net,epslist,N,seed):
    rng=random.Random(seed); ok=tot=0
    for edges,tgt in epslist[:20]:
        perm=list(range(N)); rng.shuffle(perm)
        def map_bits(bits):
            out=0
            for u in range(N):
                for v in range(N):
                    if (bits>>(u*N+v))&1: out|=1<<(perm[u]*N+perm[v])
            return out
        p1=predict(jg,net,'learned_join',edges,N); p2=predict(jg,net,'learned_join',map_bits(edges),N)
        mp=map_bits(p1)
        for idx in range(N*N):
            tot+=1; ok+= ((p2>>idx)&1)==((mp>>idx)&1)
    return ok/max(1,tot)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def main():
    t0=time.time(); checks={}; obs={}
    jg=JoinGate(11000,8); jg.train(epochs=200,lr=0.1)
    obs['join_gate_truth_acc']=jg.truth_table_acc()
    checks['join_gate_truth']=obs['join_gate_truth_acc']==1.0
    test6=gen_test(11002,80,6); test8=gen_test(11003,40,8)
    stepdata={m:gen_step(jg,m,11000+i) for i,m in enumerate(MODES) if m!='flat'}
    flatdata=gen_flat(11001)
    res={m:{6:[],8:[]} for m in MODES}; equiv=[]; weights0=None; first_net=None
    for sd in SEEDS:
        for mode in MODES:
            net=Net(DIMS[mode],sd)
            data=flatdata if mode=='flat' else stepdata[mode]
            net.train(data,sd,epochs=30,lr=0.05)
            res[mode][6].append(evaluate(jg,net,mode,test6,6))
            res[mode][8].append(evaluate(jg,net,mode,test8,8))
            if mode=='learned_join' and weights0 is None:
                mm=net.m; weights0={'W1':mm.W1,'b1':mm.b1,'W2':mm.W2,'b2':mm.b2}; first_net=net
                equiv.append(equivariance(jg,net,test6,6,sd))
    obs['means']={mode:{str(N):{k:mean([r[k] for r in res[mode][N]]) for k in ['acc','recall','precision','raw_unsound_rate','gated_verified_recall']} for N in (6,8)} for mode in MODES}
    obs['equivariance']=mean(equiv)
    l6=obs['means']['learned_join']['6']; l8=obs['means']['learned_join']['8']
    nj6=obs['means']['nojoin']['6']; fl6=obs['means']['flat']['6']
    nj8=obs['means']['nojoin']['8']; fl8=obs['means']['flat']['8']
    checks['main_m6_acc']=l6['acc']>=0.99 and l6['recall']>=0.99
    checks['main_m8_acc']=l8['acc']>=0.99 and l8['recall']>=0.99
    checks['main_beats_nojoin']=(l6['acc']-nj6['acc'])>=0.10 and (l8['acc']-nj8['acc'])>=0.10
    checks['main_beats_flat']=(l6['acc']-fl6['acc'])>=0.05 and (l8['acc']-fl8['acc'])>=0.10
    checks['controls_below_threshold']=nj6['acc']<0.90 and nj8['acc']<0.90 and fl6['acc']<0.95 and fl8['acc']<0.90
    checks['main_kernel_sound']=l6['raw_unsound_rate']==0.0 and l8['raw_unsound_rate']==0.0
    checks['equivariance']=obs['equivariance']>=0.999
    # gradcheck update net
    m=base.tb.MLP(4,12,1,1); x,y=stepdata['learned_join'][0]
    h,z=m.forward(x); p=sig(z[0]); d=p-y; ga=[[0.0]*4 for _ in range(12)]
    dh=[m.W2[0][i]*d for i in range(12)]
    for i in range(12):
        dz=dh[i]*(1-h[i]*h[i])
        for j in range(4): ga[i][j]=dz*x[j]
    eps=1e-5; ge=0.0
    for i in range(0,12,4):
        for j in range(0,4,2):
            old=m.W1[i][j]; m.W1[i][j]=old+eps; h1,z1=m.forward(x); l1=-(y*math.log(sig(z1[0])+1e-12)+(1-y)*math.log(1-sig(z1[0])+1e-12))
            m.W1[i][j]=old-eps; h2,z2=m.forward(x); l2=-(y*math.log(sig(z2[0])+1e-12)+(1-y)*math.log(1-sig(z2[0])+1e-12))
            m.W1[i][j]=old; num=(l1-l2)/(2*eps); ge=max(ge,abs(num-ga[i][j]))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    net2=Net(4,SEEDS[0]); net2.train(stepdata['learned_join'],SEEDS[0],epochs=30,lr=0.05)
    checks['deterministic']=(predict(jg,first_net,'learned_join',test6[0][0],6)==predict(jg,net2,'learned_join',test6[0][0],6) and predict(jg,first_net,'learned_join',test8[0][0],8)==predict(jg,net2,'learned_join',test8[0][0],8))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/common_join_0110.json'
    ds={'train_N':4,'test_N':[6,8],'seeds':SEEDS,'modes':MODES,'join_gate':'2->8 tanh->1 sigmoid trained on 4 AND examples; max over w common-successor','operator':'C(P)(u,v)=exists w P(u,w)&P(v,w); P<-P OR C(P)','train_density':0.22,'test_density':0.12,'K_loops':5}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    wpath=OUT/'common_join_seed11001.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    schema={'architecture':'learned common-successor join gate (shared MLP max over intermediate entities w) + shared per-pair lattice update MLP over [P,learned_join,outdeg_u,outdeg_v]; monotone K=5; OOD N=6/8; entity equivariance; nojoin/flat ablations',
            'join_gate_H':8,'update_hidden':12,'K':5,'seeds':SEEDS,'operator':'common_successor_closure'}
    manifest={'version':'neurosym_v0.0110','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/common_join_0110.json','sha256':sha(ds_path)},
      'weights':{'path':'out/common_join_seed11001.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_common_join_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0109/tools/run_learned_join_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'common_join_0110_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_common_join_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0110','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'common_join_0110_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSCOM checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSCOM gates',obs['join_gate_truth_acc'],'means',json.dumps(obs['means'],indent=1),'equiv',obs['equivariance'],'elapsed',obs['elapsed_s'],'grad',ge)
    print('G-NS-COMMON-JOIN-0110','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
