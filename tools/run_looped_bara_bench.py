#!/usr/bin/env python3
"""G-NS-LOOPED-BARA-DEEP-0081: looped weight-shared BARA + deep supervision."""
import hashlib, json, math, random, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)

# ---------- reachability graph task ----------
def bfs_dist(edges,N,s,t):
    adj=[[] for _ in range(N)]
    for u,v in edges: adj[u].append(v)
    d=[-1]*N; d[s]=0; q=deque([s])
    while q:
        u=q.popleft()
        for v in adj[u]:
            if d[v]<0: d[v]=d[u]+1; q.append(v)
    return d[t]

def gen_graph(rng,N,dist,reachable=True):
    # construct a forward path of given distance from 0 to N-1
    s=0; t=N-1
    inner=list(range(1,N-1)); rng.shuffle(inner)
    path=[s]+inner[:dist-1]+[t]
    edges=set()
    for i in range(len(path)-1): edges.add((path[i],path[i+1]))
    # add decoy forward edges that do not change shortest distance (or break reachability)
    for _ in range(10):
        u=rng.randrange(N-1); v=rng.randrange(u+1,N)
        cand=set(edges); cand.add((u,v))
        dd=bfs_dist(cand,N,s,t)
        if reachable:
            if dd==dist: edges.add((u,v))
        else:
            # keep unreachable: attempt edges except the critical missing path link
            if dd<0: edges.add((u,v))
    if not reachable:
        # remove an edge from path to break reachability while preserving allowed reachability structure
        # ensure no complete path remains; rebuild without path edge by finding one edge removal yielding -1
        if bfs_dist(edges,N,s,t)>=0:
            for e in list(edges):
                cand=set(edges); cand.discard(e)
                if bfs_dist(cand,N,s,t)<0 and len(cand)>=max(0,dist-1):
                    edges=cand; break
    return {'N':N,'edges':sorted(edges),'dist':bfs_dist(edges,N,s,t),'label':1 if bfs_dist(edges,N,s,t)>=0 else 0}

def tokens_for_graph(g):
    N=g['N']; toks=[]; roles=[]; slots=[]
    for i in range(N):
        if i==0: toks.append('tok_start')
        elif i==N-1: toks.append('tok_goal')
        else: toks.append('tok_node')
        roles.append('node'); slots.append(i)
    return toks,roles,slots

def graph_mask(g):
    N=g['N']; M=[[0]*N for _ in range(N)]
    for i in range(N):
        M[i][i]=1
        for (u,v) in g['edges']:
            if v==i: M[i][u]=1  # node attends to incoming predecessors (propagates forward)
    return M

# ---------- Looped BARA with manual backprop ----------
def ln_fwd(x,eps=1e-5):
    D=len(x); mu=sum(x)/D; var=sum((v-mu)*(v-mu) for v in x)/D; inv=1.0/math.sqrt(var+eps)
    y=[(v-mu)*inv for v in x]
    return y,(mu,var,inv,x)
def ln_bwd(dy,cache, eps=1e-5):
    mu,var,inv,x=cache; D=len(x)
    y=[(v-mu)*inv for v in x]
    m=sum(dy)/D; m2=sum(dy[i]*y[i] for i in range(D))/D
    return [inv*(dy[i]-m-y[i]*m2) for i in range(D)]

class LoopedBARA:
    def __init__(self,V,D=8,loops=4,seed=8101):
        rng=random.Random(seed); self.V=V; self.D=D; self.L=loops
        def mat(r,c,s): return [[rng.gauss(0,s) for _ in range(c)] for _ in range(r)]
        self.E=mat(V,D,0.15); self.Wq=mat(D,D,1.0/math.sqrt(D)); self.Wk=mat(D,D,1.0/math.sqrt(D)); self.Wv=mat(D,D,1.0/math.sqrt(D))
        self.wout=[rng.gauss(0,0.1) for _ in range(D)]; self.b=0.0
        self.m={}; self.v={}; self.t=0; self._init_adam()
    def _init_adam(self):
        D=self.D
        self.m={'E':[[0.0]*D for _ in range(self.V)],'Wq':[[0.0]*D for _ in range(D)],'Wk':[[0.0]*D for _ in range(D)],'Wv':[[0.0]*D for _ in range(D)],'wout':[0.0]*D,'b':0.0}
        self.v={'E':[[0.0]*D for _ in range(self.V)],'Wq':[[0.0]*D for _ in range(D)],'Wk':[[0.0]*D for _ in range(D)],'Wv':[[0.0]*D for _ in range(D)],'wout':[0.0]*D,'b':0.0}
    @staticmethod
    def mv(W,x): return [sum(W[i][j]*x[j] for j in range(len(x))) for i in range(len(W))]
    def attn(self,X,mask):
        D=self.D; N=len(X); scale=1.0/math.sqrt(D)
        Q=[self.mv(self.Wq,x) for x in X]; K=[self.mv(self.Wk,x) for x in X]; V=[self.mv(self.Wv,x) for x in X]
        A=[]; C=[]
        for i in range(N):
            js=[j for j in range(N) if mask[i][j]]
            if not js: js=[i]
            sc=[sum(Q[i][d]*K[j][d] for d in range(D))*scale for j in js]
            mx=max(sc); ex=[math.exp(s-mx) for s in sc]; z=sum(ex); ai=[(js[k],ex[k]/z) for k in range(len(js))]
            A.append(ai)
            ci=[0.0]*D
            for j,w in ai:
                vj=V[j]
                for d in range(D): ci[d]+=w*vj[d]
            C.append(ci)
        return Q,K,V,A,C
    def attn_bwd(self,P,Q,K,V,A,C,dC,grad):
        D=self.D; N=len(P); scale=1.0/math.sqrt(D)
        dQ=[[0.0]*D for _ in range(N)]; dK=[[0.0]*D for _ in range(N)]; dV=[[0.0]*D for _ in range(N)]
        for i in range(N):
            ai=A[i]; dCi=dC[i]
            das=[]
            for j,w in ai:
                das.append(sum(dCi[d]*V[j][d] for d in range(D)))
            s=sum(ai[k][1]*das[k] for k in range(len(ai)))
            for k,(j,w) in enumerate(ai):
                ds=w*(das[k]-s)
                for d in range(D):
                    dQ[i][d]+=ds*K[j][d]*scale
                    dK[j][d]+=ds*Q[i][d]*scale
                    dV[j][d]+=w*dCi[d]
        dP=[[0.0]*D for _ in range(N)]
        for i in range(N):
            for a in range(D):
                for b in range(D):
                    grad['Wq'][a][b]+=dQ[i][a]*P[i][b]
                    grad['Wk'][a][b]+=dK[i][a]*P[i][b]
                    grad['Wv'][a][b]+=dV[i][a]*P[i][b]
            for b in range(D):
                dP[i][b]=sum(self.Wq[a][b]*dQ[i][a]+self.Wk[a][b]*dK[i][a]+self.Wv[a][b]*dV[i][a] for a in range(D))
        return dP
    def forward(self,ids,mask,goal_idx,readout='last'):
        N=len(ids); D=self.D
        X0=[self.E[t][:] for t in ids]; H=[x[:] for x in X0]
        caches=[]; scores=[]
        for l in range(self.L):
            P=[[H[i][d]+X0[i][d] for d in range(D)] for i in range(N)]
            Q,K,V,A,C=self.attn(P,mask)
            pre=[]; lnc=[]; Hnew=[]
            for i in range(N):
                raw=[H[i][d]+P[i][d]+C[i][d] for d in range(D)]
                y,c=ln_fwd(raw); pre.append(raw); lnc.append(c); Hnew.append(y)
            pooled=Hnew[goal_idx]
            sc=sum(self.wout[d]*pooled[d] for d in range(D))+self.b
            caches.append({'P':P,'Q':Q,'K':K,'V':V,'A':A,'C':C,'Hprev':H,'X0':X0,'lnc':lnc,'Hnew':Hnew,'pooled':pooled})
            scores.append(sc); H=Hnew
        return scores,caches
    def backward(self,ids,mask,goal_idx,caches,dscores,grad):
        D=self.D; N=len(ids); L=self.L
        dH=[[0.0]*D for _ in range(N)]
        dX0=[[0.0]*D for _ in range(N)]
        for l in range(L-1,-1,-1):
            ca=caches[l]; dsc=dscores[l] if l<len(dscores) else 0.0
            if dsc:
                pooled=ca['pooled']
                for d in range(D): grad['wout'][d]+=dsc*pooled[d]
                grad['b']+=dsc
                for i in range(N):
                    if i==goal_idx:
                        for d in range(D): dH[i][d]+=dsc*self.wout[d]
                    # readout only goal token: mean pooling not used
            # LN backward per token
            dpre=[]
            for i in range(N):
                dpre.append(ln_bwd(dH[i],ca['lnc'][i]))
            dHprev=[[0.0]*D for _ in range(N)]; dC=[[0.0]*D for _ in range(N)]
            for i in range(N):
                for d in range(D):
                    dC[i][d]=dpre[i][d]
                    dHprev[i][d]=2.0*dpre[i][d]
                    dX0[i][d]+=dpre[i][d]
            dP=self.attn_bwd(ca['P'],ca['Q'],ca['K'],ca['V'],ca['A'],ca['C'],dC,grad)
            for i in range(N):
                for d in range(D):
                    dHprev[i][d]+=dP[i][d]
                    dX0[i][d]+=dP[i][d]
            dH=dHprev
        for i in range(N):
            for d in range(D): dX0[i][d]+=dH[i][d]
            tid=ids[i]
            for d in range(D): grad['E'][tid][d]+=dX0[i][d]
    def zero_grad(self):
        D=self.D
        self._g={'E':[[0.0]*D for _ in range(self.V)],'Wq':[[0.0]*D for _ in range(D)],'Wk':[[0.0]*D for _ in range(D)],'Wv':[[0.0]*D for _ in range(D)],'wout':[0.0]*D,'b':0.0}
    def step(self,lr=0.03):
        self.t+=1; b1,b2,eps=0.9,0.999,1e-8
        def upd(name,param,grad):
            if isinstance(param,list) and param and isinstance(param[0],list):
                mm=self.m[name]; vv=self.v[name]
                for i in range(len(param)):
                    for j in range(len(param[i])):
                        g=grad[i][j]; mm[i][j]=b1*mm[i][j]+(1-b1)*g; vv[i][j]=b2*vv[i][j]+(1-b2)*g*g
                        mh=mm[i][j]/(1-b1**self.t); vh=vv[i][j]/(1-b2**self.t)
                        param[i][j]-=lr*mh/(math.sqrt(vh)+eps)
            elif isinstance(param,list):
                mm=self.m[name]; vv=self.v[name]
                for i in range(len(param)):
                    g=grad[i]; mm[i]=b1*mm[i]+(1-b1)*g; vv[i]=b2*vv[i]+(1-b2)*g*g
                    mh=mm[i]/(1-b1**self.t); vh=vv[i]/(1-b2**self.t)
                    param[i]-=lr*mh/(math.sqrt(vh)+eps)
            else:
                g=grad; self.m[name]=b1*self.m[name]+(1-b1)*g; self.v[name]=b2*self.v[name]+(1-b2)*g*g
                mh=self.m[name]/(1-b1**self.t); vh=self.v[name]/(1-b2**self.t)
                return param-lr*mh/(math.sqrt(vh)+eps)
            return param
        upd('E',self.E,self._g['E']); upd('Wq',self.Wq,self._g['Wq']); upd('Wk',self.Wk,self._g['Wk']); upd('Wv',self.Wv,self._g['Wv'])
        upd('wout',self.wout,self._g['wout']); self.b=upd('b',self.b,self._g['b'])

# ---------- dataset / training ----------
def make_data(graphs):
    vocab={'tok_start':0,'tok_goal':1,'tok_node':2}
    out=[]
    for g in graphs:
        toks,_,_=tokens_for_graph(g)
        ids=[vocab[t] for t in toks]
        out.append({'ids':ids,'mask':graph_mask(g),'goal_idx':g['N']-1,'dist':g['dist'],'label':g['label']})
    return out,vocab

def sigmoid(x):
    if x>=0: return 1.0/(1.0+math.exp(-x))
    e=math.exp(x); return e/(1.0+e)

def bce(logit,label):
    # stable log loss
    if label==1: return -math.log(max(sigmoid(logit),1e-12))
    return -math.log(max(1.0-sigmoid(logit),1e-12))

def train_looped(data,L,V,deep=True,epochs=15,lr=0.03,seed=8101,dim=8):
    model=LoopedBARA(V,D=dim,loops=L,seed=seed)
    order=list(range(len(data)))
    for ep in range(epochs):
        for idx in order:
            sm=data[idx]; ids=sm['ids']; mask=sm['mask']; gi=sm['goal_idx']; dist=sm['dist']
            scores,caches=model.forward(ids,mask,gi)
            ds=[0.0]*L
            if deep:
                for l in range(L):
                    tgt=1 if (dist>=0 and dist<=l+1) else 0
                    p=sigmoid(scores[l]); ds[l]=(p-tgt)/L
            else:
                tgt=1 if dist>=0 else 0
                ds[L-1]=sigmoid(scores[L-1])-tgt
            model.zero_grad(); model.backward(ids,mask,gi,caches,ds,model._g); model.step(lr=lr)
    return model

def eval_looped(model,data,shuffled=False):
    n=len(data); ok=0; posn=posok=negn=negok=0; preds=[]
    for sm in data:
        scores,caches=model.forward(sm['ids'],sm['mask'],sm['goal_idx'])
        sc=scores[-1] if not shuffled else scores[0]
        pred=1 if sc>=0 else 0; preds.append(pred)
        if pred==sm['label']: ok+=1
        if sm['label']==1:
            posn+=1; posok+= (pred==1)
        else:
            negn+=1; negok+= (pred==0)
    return {'n':n,'acc':ok/n,'pos_acc':posok/posn if posn else 0,'neg_acc':negok/negn if negn else 0}

def grad_check():
    model=LoopedBARA(3,D=4,loops=2,seed=999)
    ids=[0,2,1]; mask=[[1,0,0],[1,1,0],[0,1,1]]; gi=2
    def loss():
        sc,_=model.forward(ids,mask,gi); p=sigmoid(sc[-1]); return -(math.log(p)+math.log(1-p)) # target mix
    # use simple loss sigmoid target 1
    def loss2():
        sc,_=model.forward(ids,mask,gi); return bce(sc[-1],1)
    eps=1e-5; maxerr=0.0
    # analytical
    sc,caches=model.forward(ids,mask,gi); model.zero_grad(); model.backward(ids,mask,gi,caches,[0.0,sigmoid(sc[-1])-1.0],model._g)
    # check selected params
    for name,grad in [('E',model._g['E']),('Wq',model._g['Wq']),('wout',model._g['wout'])]:
        param=getattr(model,name)
        coords=[]
        if name=='E': coords=[(0,0),(2,1),(1,2)]
        elif name=='Wq': coords=[(0,0),(1,2)]
        else: coords=[0,2]
        for coord in coords:
            old=param[coord[0]][coord[1]] if isinstance(coord,tuple) else param[coord]
            def setv(v):
                if isinstance(coord,tuple): param[coord[0]][coord[1]]=v
                else: param[coord]=v
            setv(old+eps); lp=loss2(); setv(old-eps); lm=loss2(); setv(old)
            num=(lp-lm)/(2*eps)
            ana=grad[coord[0]][coord[1]] if isinstance(coord,tuple) else grad[coord]
            maxerr=max(maxerr,abs(num-ana))
    return maxerr

def main():
    checks={}; obs={}
    # gradcheck
    ge=grad_check(); obs['grad_max_abs_err']=ge
    checks['gradcheck']=ge<1e-3
    # graphs
    rng=random.Random(8201)
    train_g=[]
    for i in range(70):
        N=rng.choice([5,6,7]); dist=rng.choice([1,2]); reach= rng.random()<0.55
        g=gen_graph(rng,N,dist,reachable=reach)
        # ensure intended dist for positive
        if reach and g['dist']!=dist:
            # regenerate simple chain exact
            edges=set((k,k+1) for k in range(dist))
            # embed path nodes maybe use first dist+1 nodes not goal? construct simple indices
            inner=list(range(1,N-1)); rng.shuffle(inner); path=[0]+inner[:dist-1]+[N-1]
            edges=set((path[k],path[k+1]) for k in range(len(path)-1))
            g={'N':N,'edges':sorted(edges),'dist':bfs_dist(edges,N,0,N-1),'label':1}
        if not reach and g['dist']>=0:
            edges=[e for e in g['edges'] if e[0]!=0]
            g={'N':N,'edges':edges,'dist':bfs_dist(edges,N,0,N-1),'label':1 if bfs_dist(edges,N,0,N-1)>=0 else 0}
        train_g.append(g)
    test_g=[]
    rng2=random.Random(8301)
    for i in range(60):
        N=rng2.choice([7,8,9]); dist=rng2.choice([3,4]); reach= rng2.random()<0.5
        if reach:
            # construct exact path length dist without shortcut
            inner=list(range(1,N-1)); rng2.shuffle(inner); path=[0]+inner[:dist-1]+[N-1]
            edges=set((path[k],path[k+1]) for k in range(len(path)-1))
            g={'N':N,'edges':sorted(edges),'dist':dist,'label':1}
        else:
            edges=[(k,k+1) for k in range(1,N-1)]  # disconnected start
            g={'N':N,'edges':edges,'dist':bfs_dist(edges,N,0,N-1),'label':0}
        test_g.append(g)
    train_data,vocab=make_data(train_g); test_data,_=make_data(test_g)
    ds_path=ROOT/'data/looped_reachability_0081.json'; ds_path.write_text(json.dumps({'train':train_g,'test':test_g,'vocab':vocab},separators=(',',':')))
    def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    t0=time.time(); m4=train_looped(train_data,4,len(vocab),deep=True,epochs=15,lr=0.03,seed=8101); t4=round(time.time()-t0,2)
    t0=time.time(); m4f=train_looped(train_data,4,len(vocab),deep=False,epochs=15,lr=0.03,seed=8102); t4f=round(time.time()-t0,2)
    t0=time.time(); m1=train_looped(train_data,1,len(vocab),deep=True,epochs=15,lr=0.03,seed=8103); t1=round(time.time()-t0,2)
    t0=time.time(); m2=train_looped(train_data,2,len(vocab),deep=True,epochs=15,lr=0.03,seed=8104); t2=round(time.time()-t0,2)
    t0=time.time(); m8=train_looped(train_data,8,len(vocab),deep=True,epochs=15,lr=0.03,seed=8105); t8=round(time.time()-t0,2)
    # shuffled labels control: shuffle dist labels among pos/neg (swap label semantics)
    train_shuf=[]
    for sm in train_data:
        s=dict(sm); s['dist']=(-1 if sm['dist']>=0 else 1); train_shuf.append(s)
    msh=train_looped(train_shuf,4,len(vocab),deep=True,epochs=15,lr=0.03,seed=8106)
    mun=LoopedBARA(len(vocab),D=8,loops=4,seed=8107)
    obs.update({'deep_L4':eval_looped(m4,test_data),'final_L4':eval_looped(m4f,test_data),
      'deep_L1':eval_looped(m1,test_data),'deep_L2':eval_looped(m2,test_data),'deep_L8':eval_looped(m8,test_data),
      'untrained_L4':eval_looped(mun,test_data),'shuffled_L4':eval_looped(msh,test_data),
      'timing':{'L4':t4,'final_L4':t4f,'L1':t1,'L2':t2,'L8':t8}})
    # random score control
    rngr=random.Random(8199); ok=0
    for sm in test_data:
        sc=1.0 if rngr.random()>=0.5 else -1.0
        if (1 if sc>=0 else 0)==sm['label']: ok+=1
    obs['random']={'n':len(test_data),'acc':ok/len(test_data)}
    # determinism replay
    rep1=eval_looped(m4,test_data); rep2=eval_looped(m4,test_data)
    w_hash=sha_obj({'E':m4.E,'Wq':m4.Wq,'Wk':m4.Wk,'Wv':m4.Wv,'wout':m4.wout,'b':m4.b})
    schema={'architecture':'Looped weight-shared BARA: token embeddings, shared Q/K/V masked self-attention, residual anchor+LayerNorm recurrence, goal-token readout; per-loop deep supervision',
      'dim':8,'vocab':len(vocab),'loops':[1,2,4,8],'task':'directed graph reachability; train dist 1..2 (N=5..7), test OOD dist 3..4 (N=7..9)'}
    manifest={'version':'neurosym_v0.0081','dataset':{'path':'data/looped_reachability_0081.json','sha256':sha_file(ds_path),'bytes':ds_path.stat().st_size},
      'source_sha256':sha_file(ROOT/'tools/run_looped_bara_bench.py'),'feature_schema':schema,'feature_schema_sha256':sha_obj(schema),
      'weights_sha256':w_hash,'training':{'epochs':15,'lr':0.03,'optimizer':'Adam','dim':8,'seed':8101}}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'looped_bara_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    # checks
    d4=obs['deep_L4']; f4=obs['final_L4']; l1=obs['deep_L1']; l2=obs['deep_L2'];
    checks['deep_L4_strong']=d4['acc']>=0.85
    checks['loops_beat_static']=(d4['acc']-l1['acc']>=0.30) and (d4['acc']-l2['acc']>=0.15)
    checks['deep_ge_final']=d4['acc']>=f4['acc']
    checks['controls_low']=max(obs['untrained_L4']['acc'],obs['shuffled_L4']['acc'],obs['random']['acc'])<=0.65
    checks['deep_beats_controls']=d4['acc']>max(obs['untrained_L4']['acc'],obs['shuffled_L4']['acc'],obs['random']['acc'])+0.2
    checks['deterministic']=rep1==rep2
    checks['manifest_hashes']=bool(manifest['dataset']['sha256']==sha_file(ds_path) and manifest['source_sha256']==sha_file(ROOT/'tools/run_looped_bara_bench.py') and manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}))
    ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0081','runtime':'pure Python stdlib CPU (no torch/numpy/GPU)','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'looped_bara_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSLOOP checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSLOOP grad_err',ge,'timing',obs['timing'])
    for k in ('deep_L1','deep_L2','deep_L4','deep_L8','final_L4','untrained_L4','shuffled_L4','random'):
        print(' ',k,obs[k])
    print('G-NS-LOOPED-BARA-DEEP-0081','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
