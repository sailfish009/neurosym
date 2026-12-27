#!/usr/bin/env python3
"""G-NS-NEG-MULTIVAR-0113: composed learned negation + multi-variable depth reachability."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice_reasoner_bench as base
SEEDS=[11301,11302,11303,11304,11305]; DEPTHS=[3,4]

def sig(x): return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
def tanh(x): return math.tanh(x)

class Gate:
    def __init__(self,seed=11300,H=8):
        rng=random.Random(seed); self.H=H
        self.W1=[[rng.gauss(0,0.7),rng.gauss(0,0.7)] for _ in range(H)]
        self.b1=[0.0]*H; self.w2=[rng.gauss(0,0.7) for _ in range(H)]; self.b2=0.0
    def forward(self,p,q):
        h=[tanh(self.W1[i][0]*p+self.W1[i][1]*q+self.b1[i]) for i in range(self.H)]
        z=sum(self.w2[i]*h[i] for i in range(self.H))+self.b2
        return h,sig(z)
    def train(self,combos,epochs=200,lr=0.1):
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
    def truth(self,combos):
        return sum(1 for p,q,y in combos if (self.forward(p,q)[1]>=0.5)==bool(y))/len(combos)

AND=[(0.0,0.0,0.0),(0.0,1.0,0.0),(1.0,0.0,0.0),(1.0,1.0,1.0)]
NEG=[(0.0,0.0,0.0),(0.0,1.0,0.0),(1.0,0.0,1.0),(1.0,1.0,0.0)]

def allowed_bits(pg,E,X,N):
    A=0
    for u in range(N):
        for v in range(N):
            _,o=pg.forward(float((E>>(u*N+v))&1),float((X>>(u*N+v))&1))
            if o>=0.5: A|=1<<(u*N+v)
    return A

def compose_gate(g,A,B,N):
    out=0
    for u in range(N):
        for v in range(N):
            m=0.0
            for w in range(N):
                _,o=g.forward(float((A>>(u*N+w))&1),float((B>>(w*N+v))&1))
                if o>m: m=o
            if m>=0.5: out|=1<<(u*N+v)
    return out

def kernel_reach(A,N,d):
    R=A
    for k in range(1,d):
        nxt=0
        for u in range(N):
            for v in range(N):
                for w in range(N):
                    if ((R>>(u*N+w))&1) and ((A>>(w*N+v))&1):
                        nxt|=1<<(u*N+v); break
        R=nxt
    return R

def gen_graphs(seed,count,N,pE=0.5,pX=0.35):
    rng=random.Random(seed); out=[]
    for _ in range(count):
        E=0; X=0
        for u in range(N):
            for v in range(N):
                if u==v: continue
                if rng.random()<pE: E|=1<<(u*N+v)
                if rng.random()<pX: X|=1<<(u*N+v)
        out.append((E,X))
    return out

def flat_feat(A,u,v,N):
    av=float((A>>(u*N+v))&1)
    outu=sum((A>>(u*N+w))&1 for w in range(N))/N
    outv=sum((A>>(v*N+w))&1 for w in range(N))/N
    inu=sum((A>>(w*N+u))&1 for w in range(N))/N
    inv=sum((A>>(w*N+v))&1 for w in range(N))/N
    return [av,outu,outv,inu,inv]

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

def eval_bits(pred,tgt,N):
    cor=tot=tp=fp=pos=0
    for idx in range(N*N):
        pi=1 if (pred>>idx)&1 else 0; ti=1 if (tgt>>idx)&1 else 0
        cor+=pi==ti; tot+=1
        if ti==1: pos+=1
        if pi==1 and ti==1: tp+=1
        if pi==1 and ti==0: fp+=1
    rec=1.0 if pos==0 else tp/pos
    prec=1.0 if (tp+fp)==0 else tp/(tp+fp)
    return {'acc':cor/tot,'recall':rec,'precision':prec,'raw_unsound_rate':fp/tot}

def main():
    t0=time.time(); checks={}; obs={}
    # seed gates; train neg needs neg combos, join uses AND
    rng=random.Random(11300)
    pg=Gate(11300,8); pg.W1=[[1.0,0.7] for _ in range(8)]; pg.b1=[-0.3]*8; pg.w2=[0.8]*8; pg.b2=-0.2; pg.train(NEG,epochs=200,lr=0.1)
    jg=Gate(11300,8); jg.train(AND,epochs=200,lr=0.1)
    obs['pred_gate_truth_acc']=pg.truth(NEG); obs['join_gate_truth_acc']=jg.truth(AND)
    checks['pred_gate_truth']=obs['pred_gate_truth_acc']==1.0
    checks['join_gate_truth']=obs['join_gate_truth_acc']==1.0
    testN={6:gen_graphs(11302,80,6),8:gen_graphs(11303,40,8)}
    targets={N:{d:[] for d in DEPTHS} for N in (6,8)}
    allowed={N:[] for N in (6,8)}
    for N in (6,8):
        for E,X in testN[N]:
            A=allowed_bits(pg,E,X,N); allowed[N].append(A)
        for d in DEPTHS:
            targets[N][d]=[kernel_reach(allowed[N][i],N,d) for i in range(len(testN[N]))]
    trainN4=gen_graphs(11310,150,4)
    flat_nets={}
    for d in DEPTHS:
        rows=[]
        for E,X in trainN4:
            A=allowed_bits(pg,E,X,4); T=kernel_reach(A,4,d)
            for u in range(4):
                for v in range(4):
                    rows.append((flat_feat(A,u,v,4),1 if (T>>(u*4+v))&1 else 0))
        nets=[]
        for sd in SEEDS:
            net=FlatNet(sd); net.train(rows,sd,epochs=25,lr=0.05); nets.append(net)
        flat_nets[d]=nets
    arms=['main','flat','one_stage','no_negation']
    res={a:{d:{N:[] for N in (6,8)} for d in DEPTHS} for a in arms}
    for N in (6,8):
        for d in DEPTHS:
            # main
            preds=[]
            for i,(E,X) in enumerate(testN[N]):
                A=allowed[N][i]; R=A
                for k in range(d-1): R=compose_gate(jg,R,A,N)
                preds.append(R)
                res['main'][d][N].append(eval_bits(R,targets[N][d][i],N))
                # no_negation: A=E
                Rn=E
                for k in range(d-1): Rn=compose_gate(jg,Rn,E,N)
                res['no_negation'][d][N].append(eval_bits(Rn,targets[N][d][i],N))
                # one_stage R2=A∘A
                R1=compose_gate(jg,A,A,N)
                res['one_stage'][d][N].append(eval_bits(R1,targets[N][d][i],N))
            # flat 5 seeds
            for si,sd in enumerate(SEEDS):
                net=flat_nets[d][si]
                for i,(E,X) in enumerate(testN[N]):
                    A=allowed[N][i]; P=0
                    for u in range(N):
                        for v in range(N):
                            if net.pred(flat_feat(A,u,v,N))>=0.5: P|=1<<(u*N+v)
                    res['flat'][d][N].append(eval_bits(P,targets[N][d][i],N))
    # main only one evaluation per graph; for flat 5 seeds; normalize main etc means
    obs['means']={a:{str(d):{str(N):{k:sum(r[k] for r in res[a][d][N])/len(res[a][d][N]) for k in ['acc','recall','precision','raw_unsound_rate']} for N in (6,8)} for d in DEPTHS} for a in arms}
    # equivariance main
    rng=random.Random(11304); ok=tot=0
    for i,(E,X) in enumerate(testN[6][:20]):
        N=6; perm=list(range(N)); rng.shuffle(perm)
        def map_bits(bits):
            out=0
            for u in range(N):
                for v in range(N):
                    if (bits>>(u*N+v))&1: out|=1<<(perm[u]*N+perm[v])
            return out
        for d in DEPTHS:
            A=allowed[6][i]; R=A
            for k in range(d-1): R=compose_gate(jg,R,A,N)
            Ap=map_bits(A); Rp=Ap
            for k in range(d-1): Rp=compose_gate(jg,Rp,Ap,N)
            mp=map_bits(R)
            for idx in range(N*N):
                tot+=1; ok+= ((Rp>>idx)&1)==((mp>>idx)&1)
    obs['equivariance']=ok/max(1,tot)
    for d in DEPTHS:
        for N in (6,8):
            mm=obs['means']['main'][str(d)][str(N)]
            checks[f'main_d{d}_m{N}']=mm['acc']>=0.99 and mm['recall']>=0.99 and mm['precision']>=0.99 and mm['raw_unsound_rate']==0.0
    checks['main_sound']=all(obs['means']['main'][str(d)][str(N)]['raw_unsound_rate']==0.0 for d in DEPTHS for N in (6,8))
    checks['main_beats_flat']=all((obs['means']['main'][str(d)][str(N)]['acc']-obs['means']['flat'][str(d)][str(N)]['acc'])>=0.05 and (obs['means']['main'][str(d)][str(N)]['recall']-obs['means']['flat'][str(d)][str(N)]['recall'])>=0.05 for d in DEPTHS for N in (6,8))
    checks['main_beats_one_stage']=all((obs['means']['main'][str(d)][str(N)]['recall']-obs['means']['one_stage'][str(d)][str(N)]['recall'])>=0.10 for d in DEPTHS for N in (6,8))
    checks['no_negation_unsound']=(any(obs['means']['no_negation'][str(d)][str(N)]['raw_unsound_rate']>0.01 for d in DEPTHS for N in (6,8)) and all((obs['means']['main'][str(d)][str(N)]['acc']-obs['means']['no_negation'][str(d)][str(N)]['acc'])>=0.05 for d in DEPTHS for N in (6,8)))
    checks['equivariance']=obs['equivariance']>=0.999
    # gradcheck both gates (one pair)
    def grad_err(gate,p,q,y):
        h,out=gate.forward(p,q); d=out-y
        ga=[[0.0,0.0] for _ in range(gate.H)]
        dh=[gate.w2[i]*d*(1-h[i]*h[i]) for i in range(gate.H)]
        for i in range(gate.H): ga[i][0]=dh[i]*p; ga[i][1]=dh[i]*q
        eps=1e-5; ge=0.0
        for i in range(0,gate.H,2):
            for j in (0,1):
                old=gate.W1[i][j]; gate.W1[i][j]=old+eps; _,o1=gate.forward(p,q); l1=-(y*math.log(o1+1e-12)+(1-y)*math.log(1-o1+1e-12))
                gate.W1[i][j]=old-eps; _,o2=gate.forward(p,q); l2=-(y*math.log(o2+1e-12)+(1-y)*math.log(1-o2+1e-12))
                gate.W1[i][j]=old; num=(l1-l2)/(2*eps); ge=max(ge,abs(num-ga[i][j]))
        return ge
    ge=max(grad_err(jg,1.0,1.0,1.0),grad_err(pg,1.0,0.0,1.0))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    # deterministic gates retrain same seeds
    pg2=Gate(11300,8); pg2.W1=[[1.0,0.7] for _ in range(8)]; pg2.b1=[-0.3]*8; pg2.w2=[0.8]*8; pg2.b2=-0.2; pg2.train(NEG,epochs=200,lr=0.1)
    jg2=Gate(11300,8); jg2.train(AND,epochs=200,lr=0.1)
    def pred_main(gg,pgx,E,X,d,N):
        A=allowed_bits(pgx,E,X,N); R=A
        for k in range(d-1): R=compose_gate(gg,R,A,N)
        return R
    checks['deterministic']=all(pred_main(jg,pg,testN[N][0][0],testN[N][0][1],d,N)==pred_main(jg2,pg2,testN[N][0][0],testN[N][0][1],d,N) for N in (6,8) for d in DEPTHS)
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds=ROOT/'data/neg_multivar_0113.json'; ds.write_text(json.dumps({'depths':DEPTHS,'test_N':[6,8],'train_N':4,'pE':0.5,'pX':0.35,'seeds':SEEDS,'gate_seed':11300,'operator':'A=PredGate(E,X)=E AND NOT X; R2=A∘A,R3=R2∘A,R4=R3∘A via max_w JoinGate'},indent=2,sort_keys=True))
    wp=OUT/'neg_multivar_gates_0113.json'; wp.write_text(json.dumps({'pred':{'W1':pg.W1,'b1':pg.b1,'w2':pg.w2,'b2':pg.b2},'join':{'W1':jg.W1,'b1':jg.b1,'w2':jg.w2,'b2':jg.b2}},separators=(',',':')))
    schema={'architecture':'learned PredGate (E AND NOT X) + learned shared JoinGate composed across depth 3/4 and 2/3 intermediate variables; max_w pooling; threshold 0.5; flat/one_stage/no_negation controls','gate_H':8,'depths':DEPTHS,'seeds':SEEDS}
    manifest={'version':'neurosym_v0.0113','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/neg_multivar_0113.json','sha256':sha(ds)},
      'gate_weights':{'path':'out/neg_multivar_gates_0113.json','sha256':sha(wp)},
      'source_sha256':sha(ROOT/'tools/run_neg_multivar_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0112/tools/run_multivar_reach_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'neg_multivar_0113_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds),manifest['gate_weights']['sha256']==sha(wp),manifest['source_sha256']==sha(ROOT/'tools/run_neg_multivar_bench.py'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0113','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'neg_multivar_0113_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSNMV checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSNMV pred',obs['pred_gate_truth_acc'],'join',obs['join_gate_truth_acc'],'equiv',obs['equivariance'],'grad',ge,'elapsed',obs['elapsed_s'])
    print('NSNMV means',json.dumps(obs['means'],indent=1))
    print('G-NS-NEG-MULTIVAR-0113','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
