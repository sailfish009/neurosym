#!/usr/bin/env python3
"""G-NS-MULTIVAR-REACH-0112: shared learned JoinGate composed across bound variables/depth."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice_reasoner_bench as base
SEEDS=[11201,11202,11203,11204,11205]
DEPTHS=[3,4]

def sig(x): return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
def tanh(x): return math.tanh(x)

class JoinGate:
    def __init__(self,seed=11200,H=8):
        rng=random.Random(seed); self.H=H
        self.W1=[[rng.gauss(0,0.7),rng.gauss(0,0.7)] for _ in range(H)]
        self.b1=[0.0]*H; self.w2=[rng.gauss(0,0.7) for _ in range(H)]; self.b2=0.0
    def forward(self,p,q):
        h=[tanh(self.W1[i][0]*p+self.W1[i][1]*q+self.b1[i]) for i in range(self.H)]
        z=sum(self.w2[i]*h[i] for i in range(self.H))+self.b2
        return h,sig(z)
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
            for i in range(self.H):
                self.W1[i][0]-=lr*g['W1'][i][0]; self.W1[i][1]-=lr*g['W1'][i][1]
                self.b1[i]-=lr*g['b1'][i]; self.w2[i]-=lr*g['w2'][i]
            self.b2-=lr*g['b2']
    def truth_acc(self):
        combos=[(0.0,0.0,0.0),(0.0,1.0,0.0),(1.0,0.0,0.0),(1.0,1.0,1.0)]
        return sum(1 for p,q,y in combos if (self.forward(p,q)[1]>=0.5)==bool(y))/4

def compose_gate(g,A,B,N):
    out=0
    for u in range(N):
        for v in range(N):
            m=0.0
            for w in range(N):
                p=float((A>>(u*N+w))&1); q=float((B>>(w*N+v))&1)
                _,o=g.forward(p,q)
                if o>m: m=o
            if m>=0.5: out|=1<<(u*N+v)
    return out

def kernel_reach(E,N,d):
    R=E
    for k in range(1,d):
        nxt=0
        for u in range(N):
            for v in range(N):
                for w in range(N):
                    if ((R>>(u*N+w))&1) and ((E>>(w*N+v))&1):
                        nxt|=1<<(u*N+v); break
        R=nxt
    return R

def gen_graphs(seed,count,N,p=0.5):
    rng=random.Random(seed); out=[]
    for _ in range(count):
        E=0
        for u in range(N):
            for v in range(N):
                if u!=v and rng.random()<p: E|=1<<(u*N+v)
        out.append(E)
    return out

def flat_feat(E,u,v,N):
    ed=float((E>>(u*N+v))&1)
    outu=sum((E>>(u*N+w))&1 for w in range(N))/N
    outv=sum((E>>(v*N+w))&1 for w in range(N))/N
    inu=sum((E>>(w*N+u))&1 for w in range(N))/N
    inv=sum((E>>(w*N+v))&1 for w in range(N))/N
    return [ed,outu,outv,inu,inv]

class FlatNet:
    def __init__(self,seed,dim=5,hidden=12): self.m=base.tb.MLP(dim,hidden,1,seed); self.h=hidden; self.d=dim
    def pred(self,x): return sig(self.m.forward(x)[1][0])
    def train(self,rows,seed,epochs=25,lr=0.05,bs=32):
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
                        for j in range(self.d): G['W1'][i][j]+=dz*x[j]
                inv=1.0/len(batch)
                for k in ('W1','W2'): G[k]=[[v*inv for v in row] for row in G[k]]
                for k in ('b1','b2'): G[k]=[v*inv for v in G[k]]
                self.m.step(G,lr=lr)

def metrics(preds, targets):
    cor=tot=tp=fp=pos=0
    for P,T,N in zip(preds,targets,[len(preds[0])] if False else [0]):
        pass
    # separate helper below

def eval_bits(pred,tgt,N):
    cor=tot=tp=fp=pos=0
    for idx in range(N*N):
        pi=1 if (pred>>idx)&1 else 0; ti=1 if (tgt>>idx)&1 else 0
        cor+=pi==ti; tot+=1
        if ti==1: pos+=1
        if pi==1 and ti==1: tp+=1
        if pi==1 and ti==0: fp+=1
    return {'acc':cor/tot,'recall':tp/max(1,pos),'precision':tp/max(1,tp+fp),'raw_unsound_rate':fp/tot}

def eval_arm(g,flat_by_depth,N,targets,arm,depth):
    # flat_by_depth: dict depth->list nets per seed; use seed index 0 for aggregate? call per seed separately below
    return None

def main():
    t0=time.time(); checks={}; obs={}
    g=JoinGate(11200,8); g.train(epochs=200,lr=0.1)
    obs['join_gate_truth_acc']=g.truth_acc(); checks['join_gate_truth']=obs['join_gate_truth_acc']==1.0
    testN={6:gen_graphs(11202,80,6),8:gen_graphs(11203,40,8)}
    targets={N:{d:[kernel_reach(E,N,d) for E in testN[N]] for d in DEPTHS} for N in (6,8)}
    # train flat nets on N=4 per depth per seed
    trainN4={d:gen_graphs(11210+d,150,4) for d in DEPTHS}
    flat_nets={}
    for d in DEPTHS:
        rows_by_seed=[]
        for E in trainN4[d]:
            T=kernel_reach(E,4,d)
            for u in range(4):
                for v in range(4):
                    rows_by_seed.append((flat_feat(E,u,v,4),1 if (T>>(u*4+v))&1 else 0))
        nets=[]
        for sd in SEEDS:
            net=FlatNet(sd); net.train(rows_by_seed,sd,epochs=25,lr=0.05); nets.append(net)
        flat_nets[d]=nets
    res={'main':{d:{N:[] for N in (6,8)} for d in DEPTHS},
         'flat':{d:{N:[] for N in (6,8)} for d in DEPTHS},
         'one_stage':{d:{N:[] for N in (6,8)} for d in DEPTHS}}
    equiv=[]
    for N in (6,8):
        for d in DEPTHS:
            # main deterministic (one gate, no randomness at eval)
            preds=[]
            for E in testN[N]:
                R=E
                for k in range(d-1): R=compose_gate(g,R,E,N)
                preds.append(R)
            for idx in range(len(testN[N])):
                m=eval_bits(preds[idx],targets[N][d][idx],N)
                res['main'][d][N].append(m)
            # one stage: R2=E∘E regardless of d
            spreds=[]
            for E in testN[N]:
                R=compose_gate(g,E,E,N); spreds.append(R)
            for idx in range(len(testN[N])):
                res['one_stage'][d][N].append(eval_bits(spreds[idx],targets[N][d][idx],N))
            # flat per seed
            for si,sd in enumerate(SEEDS):
                net=flat_nets[d][si]
                fp=[]
                for E in testN[N]:
                    P=0
                    for u in range(N):
                        for v in range(N):
                            if net.pred(flat_feat(E,u,v,N))>=0.5: P|=1<<(u*N+v)
                    fp.append(P)
                for idx in range(len(testN[N])):
                    res['flat'][d][N].append(eval_bits(fp[idx],targets[N][d][idx],N))
    obs['means']={arm:{str(d):{str(N):{k:sum(r[k] for r in res[arm][d][N])/len(res[arm][d][N]) for k in ['acc','recall','precision','raw_unsound_rate']} for N in (6,8)} for d in DEPTHS} for arm in ('main','flat','one_stage')}
    # equivariance main depth 3/4 N6
    rng=random.Random(11204); ok=tot=0
    for E in testN[6][:20]:
        N=6; perm=list(range(N)); rng.shuffle(perm)
        def map_bits(bits):
            out=0
            for u in range(N):
                for v in range(N):
                    if (bits>>(u*N+v))&1: out|=1<<(perm[u]*N+perm[v])
            return out
        for d in DEPTHS:
            R=E
            for k in range(d-1): R=compose_gate(g,R,E,N)
            R2=map_bits(R); Ep=map_bits(E)
            P=Ep
            for k in range(d-1): P=compose_gate(g,P,Ep,N)
            for idx in range(N*N):
                tot+=1; ok+= ((P>>idx)&1)==((R2>>idx)&1)
    obs['equivariance']=ok/max(1,tot)
    # checks
    for d in DEPTHS:
        for N in (6,8):
            mm=obs['means']['main'][str(d)][str(N)]
            checks[f'main_d{d}_m{N}']=mm['acc']>=0.99 and mm['recall']>=0.99 and mm['precision']>=0.99 and mm['raw_unsound_rate']==0.0
    checks['main_sound']=all(obs['means']['main'][str(d)][str(N)]['raw_unsound_rate']==0.0 for d in DEPTHS for N in (6,8))
    checks['main_beats_flat']=all((obs['means']['main'][str(d)][str(N)]['acc']-obs['means']['flat'][str(d)][str(N)]['acc'])>=0.08 and (obs['means']['main'][str(d)][str(N)]['recall']-obs['means']['flat'][str(d)][str(N)]['recall'])>=0.08 for d in DEPTHS for N in (6,8))
    checks['main_beats_one_stage']=all((obs['means']['main'][str(d)][str(N)]['recall']-obs['means']['one_stage'][str(d)][str(N)]['recall'])>=0.10 for d in DEPTHS for N in (6,8))
    checks['equivariance']=obs['equivariance']>=0.999
    # gradcheck gate
    p,q,y=1.0,1.0,1.0; h,out=g.forward(p,q); d=out-y
    ga=[[0.0,0.0] for _ in range(g.H)]; dh=[g.w2[i]*d*(1-h[i]*h[i]) for i in range(g.H)]
    for i in range(g.H):
        ga[i][0]=dh[i]*p; ga[i][1]=dh[i]*q
    eps=1e-5; ge=0.0
    for i in range(0,g.H,2):
        for j in (0,1):
            old=g.W1[i][j]; g.W1[i][j]=old+eps; _,o1=g.forward(p,q); l1=-(y*math.log(o1+1e-12)+(1-y)*math.log(1-o1+1e-12))
            g.W1[i][j]=old-eps; _,o2=g.forward(p,q); l2=-(y*math.log(o2+1e-12)+(1-y)*math.log(1-o2+1e-12))
            g.W1[i][j]=old; num=(l1-l2)/(2*eps); ge=max(ge,abs(num-ga[i][j]))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    g2=JoinGate(11200,8); g2.train(epochs=200,lr=0.1)
    def pred_main(gg,E,d,N):
        R=E
        for k in range(d-1): R=compose_gate(gg,R,E,N)
        return R
    checks['deterministic']=all(pred_main(g,testN[N][0],d,N)==pred_main(g2,testN[N][0],d,N) for N in (6,8) for d in DEPTHS)
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds=ROOT/'data/multivar_reach_0112.json'; ds.write_text(json.dumps({'depth':DEPTHS,'test_N':[6,8],'train_N':4,'p':0.5,'seeds':SEEDS,'gate_seed':11200,'operator':'C(A,B)(u,v)=exists w A(u,w)&B(w,v) via max_w learned JoinGate; R2=E∘E, R3=R2∘E, R4=R3∘E'},indent=2,sort_keys=True))
    wp=OUT/'multivar_reach_gate_0112.json'; wp.write_text(json.dumps({'W1':g.W1,'b1':g.b1,'w2':g.w2,'b2':g.b2},separators=(',',':')))
    schema={'architecture':'single shared learned JoinGate reused zero-shot across depth/variables; relation composition max_w; depth3=2 intermediate vars, depth4=3; flat MLP baseline; one_stage ablation','gate_H':8,'update':'none (boolean threshold 0.5)','depths':DEPTHS,'seeds':SEEDS}
    manifest={'version':'neurosym_v0.0112','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/multivar_reach_0112.json','sha256':sha(ds)},
      'gate_weights':{'path':'out/multivar_reach_gate_0112.json','sha256':sha(wp)},
      'source_sha256':sha(ROOT/'tools/run_multivar_reach_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0111/tools/run_neg_join_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'multivar_reach_0112_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds),manifest['gate_weights']['sha256']==sha(wp),manifest['source_sha256']==sha(ROOT/'tools/run_multivar_reach_bench.py'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0112','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'multivar_reach_0112_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSMV checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSMV join_truth',obs['join_gate_truth_acc'],'equiv',obs['equivariance'],'grad',ge,'elapsed',obs['elapsed_s'])
    print('NSMV means',json.dumps(obs['means'],indent=1))
    print('G-NS-MULTIVAR-REACH-0112','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
