#!/usr/bin/env python3
"""G-NS-BOX-ORDER-ENTAILMENT-0085: Box/Order geometric entailment vs bilinear."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)

def sigmoid(x):
    if x>=0: return 1.0/(1.0+math.exp(-x))
    e=math.exp(x); return e/(1.0+e)

def gen_hierarchy(seed,n=12):
    rng=random.Random(seed)
    parent=[-1]
    levels=[0]
    for i in range(1,n):
        # random earlier parent, bias shallow/branching
        p=rng.randrange(max(0,i-4),i)
        parent.append(p); levels.append(levels[p]+1)
    # ancestor sets for each node (bitmask of strict ancestors)
    anc=[]
    for i in range(n):
        s=set(); cur=parent[i]
        while cur>=0:
            s.add(cur); cur=parent[cur]
        anc.append(s)
    return {'n':n,'parent':parent,'anc':[sorted(x) for x in anc],'levels':levels}

def pairs_for(h):
    n=h['n']; anc=h['anc']; parent=h['parent']
    direct=[(i,parent[i]) for i in range(1,n)]
    direct_set=set(direct)
    transitive=[]
    for i in range(n):
        for a in anc[i]:
            if (i,a) not in direct_set: transitive.append((i,a))
    incomparable=[]
    for i in range(n):
        for j in range(n):
            if i!=j and j not in anc[i] and i not in anc[j]: incomparable.append((i,j))
    rng=random.Random(hash(tuple(parent)) & 0xffffffff)
    rng.shuffle(incomparable)
    return direct, transitive, incomparable

# ---------- Order embedding ----------
class OrderModel:
    def __init__(self,n,D=8,seed=8501):
        rng=random.Random(seed); self.n=n; self.D=D
        self.V=[[rng.gauss(0,0.1) for _ in range(D)] for _ in range(n)]
        self.m=[[0.0]*D for _ in range(n)]; self.v=[[0.0]*D for _ in range(n)]; self.t=0
    def score(self,a,b):
        return min(self.V[b][d]-self.V[a][d] for d in range(self.D))
    def step(self,lr=0.05):
        self.t+=1; b1,b2,eps=0.9,0.999,1e-8
        for i in range(self.n):
            for d in range(self.D):
                g=self._g[i][d]; self.m[i][d]=b1*self.m[i][d]+(1-b1)*g
                self.v[i][d]=b2*self.v[i][d]+(1-b2)*g*g
                mh=self.m[i][d]/(1-b1**self.t); vh=self.v[i][d]/(1-b2**self.t)
                self.V[i][d]-=lr*mh/(math.sqrt(vh)+eps)

def train_order(model,pairs,neg_pairs,epochs=200,lr=0.02,margin=0.2):
    D=model.D
    for ep in range(epochs):
        grads=[[0.0]*D for _ in range(model.n)]
        for (a,b) in pairs:
            # positive A subset B: v_b - v_a >= margin all dims
            for d in range(D):
                diff=model.V[b][d]-model.V[a][d]
                if diff<margin:
                    # loss margin-diff; dL/dvb=-1,dL/dva=+1
                    grads[b][d]-=1.0; grads[a][d]+=1.0
        for (a,b) in neg_pairs:
            # negative A not subset B: need some dim v_a - v_b >= margin
            diffs=[model.V[a][d]-model.V[b][d] for d in range(D)]
            mx=max(diffs); k=diffs.index(mx)
            if mx<margin:
                # loss margin - (v_a[k]-v_b[k]); dL/dva=-1, dL/dvb=+1
                grads[a][k]-=1.0; grads[b][k]+=1.0
        model._g=grads; model.step(lr=lr)

# ---------- Box embedding ----------
class BoxModel:
    def __init__(self,n,D=8,seed=8501):
        rng=random.Random(seed); self.n=n; self.D=D
        self.L=[[rng.gauss(0,0.15) for _ in range(D)] for _ in range(n)]
        self.H=[[rng.gauss(0,0.15) for _ in range(D)] for _ in range(n)]
        # ensure H>=L init by sorting if needed
        for i in range(n):
            for d in range(D):
                if self.H[i][d]<self.L[i][d]: self.L[i][d],self.H[i][d]=self.H[i][d],self.L[i][d]
        self.mL=[[0.0]*D for _ in range(n)]; self.vL=[[0.0]*D for _ in range(n)]
        self.mH=[[0.0]*D for _ in range(n)]; self.vH=[[0.0]*D for _ in range(n)]; self.t=0
    def violation(self,a,b):
        # containment A subset B violation = sum relu(L_b - L_a)+relu(H_a - H_b)
        v=0.0
        for d in range(self.D):
            v+=max(0.0,self.L[b][d]-self.L[a][d])+max(0.0,self.H[a][d]-self.H[b][d])
        return v
    def score(self,a,b): return -self.violation(a,b)
    def step(self,lr=0.05):
        self.t+=1; b1,b2,eps=0.9,0.999,1e-8
        for mat,m,v in ((self.L,self.mL,self.vL),(self.H,self.mH,self.vH)):
            for i in range(self.n):
                for d in range(self.D):
                    g=self._gL[i][d] if mat is self.L else self._gH[i][d]
                    m[i][d]=b1*m[i][d]+(1-b1)*g; v[i][d]=b2*v[i][d]+(1-b2)*g*g
                    mh=m[i][d]/(1-b1**self.t); vh=v[i][d]/(1-b2**self.t)
                    mat[i][d]-=lr*mh/(math.sqrt(vh)+eps)

def train_box(model,pairs,neg_pairs,epochs=200,lr=0.02,margin=0.2):
    D=model.D
    for ep in range(epochs):
        gL=[[0.0]*D for _ in range(model.n)]; gH=[[0.0]*D for _ in range(model.n)]
        for (a,b) in pairs:
            # A subset B: L_b <= L_a - margin? want L_a - L_b >= margin; H_b - H_a >= margin
            for d in range(D):
                diffL=model.L[a][d]-model.L[b][d]
                if diffL<margin:
                    # loss margin-diffL; d/dLa=-1,d/dLb=+1
                    gL[a][d]-=1.0; gL[b][d]+=1.0
                diffH=model.H[b][d]-model.H[a][d]
                if diffH<margin:
                    gH[b][d]-=1.0; gH[a][d]+=1.0
        for (a,b) in neg_pairs:
            # not contained: max over (L_b-L_a) or (H_a-H_b) >= margin
            vals=[]; kinds=[]; dims=[]
            for d in range(D):
                vals.append(model.L[b][d]-model.L[a][d]); kinds.append('L'); dims.append(d)
                vals.append(model.H[a][d]-model.H[b][d]); kinds.append('H'); dims.append(d)
            mx=max(vals); k=vals.index(mx)
            if mx<margin:
                d=dims[k]
                if kinds[k]=='L':
                    # loss margin-(Lb-La): d/dLb=-1, d/dLa=+1
                    gL[b][d]-=1.0; gL[a][d]+=1.0
                else:
                    # loss margin-(Ha-Hb): d/dHa=-1, d/dHb=+1
                    gH[a][d]-=1.0; gH[b][d]+=1.0
        model._gL=gL; model._gH=gH; model.step(lr=lr)

# ---------- Bilinear flat baseline ----------
class Bilinear:
    def __init__(self,n,D=8,seed=8501):
        rng=random.Random(seed); self.n=n; self.D=D
        self.E=[[rng.gauss(0,0.1) for _ in range(D)] for _ in range(n)]
        self.W=[[rng.gauss(0,1.0/math.sqrt(D)) for _ in range(D)] for _ in range(D)]
        self.b=0.0
        self.mE=[[0.0]*D for _ in range(n)]; self.vE=[[0.0]*D for _ in range(n)]
        self.mW=[[0.0]*D for _ in range(D)]; self.vW=[[0.0]*D for _ in range(D)]
        self.mb=0.0; self.vb=0.0; self.t=0
    def score(self,a,b):
        u=self.E[a]; v=self.E[b]
        return sum(u[i]*self.W[i][j]*v[j] for i in range(self.D) for j in range(self.D))+self.b
    def step(self,lr=0.05):
        self.t+=1; b1,b2,eps=0.9,0.999,1e-8
        for mat,m,v in ((self.E,self.mE,self.vE),(self.W,self.mW,self.vW)):
            for i in range(len(mat)):
                for j in range(len(mat[i])):
                    g=self._gE[i][j] if mat is self.E else self._gW[i][j]
                    m[i][j]=b1*m[i][j]+(1-b1)*g; v[i][j]=b2*v[i][j]+(1-b2)*g*g
                    mh=m[i][j]/(1-b1**self.t); vh=v[i][j]/(1-b2**self.t)
                    mat[i][j]-=lr*mh/(math.sqrt(vh)+eps)
        g=self._gb; self.mb=b1*self.mb+(1-b1)*g; self.vb=b2*self.vb+(1-b2)*g*g
        self.b-=lr*(self.mb/(1-b1**self.t))/(math.sqrt(self.vb/(1-b2**self.t))+eps)

def train_bilinear(model,pairs,neg_pairs,epochs=120,lr=0.05):
    D=model.D
    for ep in range(epochs):
        gE=[[0.0]*D for _ in range(model.n)]; gW=[[0.0]*D for _ in range(D)]; gb=0.0
        for (a,b,label) in [(x,y,1) for x,y in pairs]+[(x,y,0) for x,y in neg_pairs]:
            u=model.E[a]; v=model.E[b]
            z=sum(u[i]*model.W[i][j]*v[j] for i in range(D) for j in range(D))+model.b
            p=sigmoid(z); d=p-label
            gb+=d
            for i in range(D):
                for j in range(D):
                    gW[i][j]+=d*u[i]*v[j]
            # dL/du_i = d * sum_j W_ij v_j
            for i in range(D):
                gE[a][i]+=d*sum(model.W[i][j]*v[j] for j in range(D))
            for j in range(D):
                gE[b][j]+=d*sum(u[i]*model.W[i][j] for i in range(D))
        model._gE=gE; model._gW=gW; model._gb=gb; model.step(lr=lr)

def eval_model(model,h,direct,trans,neg,model_kind):
    if model_kind=='order': score=lambda a,b: model.score(a,b) if isinstance(model,OrderModel) else None
    elif model_kind=='box': score=lambda a,b: model.score(a,b)
    else: score=lambda a,b: model.score(a,b)
    def pred(a,b):
        if isinstance(model,Bilinear): return 1 if score(a,b)>=0 else 0
        if isinstance(model,OrderModel): return 1 if score(a,b)>0 else 0
        if isinstance(model,BoxModel): return 1 if model.violation(a,b)<=1e-6 else 0
        return 0
    dpos=sum(1 for a,b in direct if pred(a,b)==1)/len(direct)
    trec=sum(1 for a,b in trans if pred(a,b)==1)/len(trans)
    nrej=sum(1 for a,b in neg if pred(a,b)==0)/len(neg)
    bal=(trec+nrej)/2
    # transitivity consistency on all pairs of direct/transitive predicted positive edges:
    # if pred(a,b)=1 and pred(b,c)=1 then pred(a,c) must be 1
    n=h['n']; edges=direct+trans
    # sample all triples where two predicted edges chain (use true ancestor edges for speed)
    anc=h['anc']; bad=tot=0
    for a in range(n):
        for b in anc[a]:
            if pred(a,b)!=1: continue
            for c in anc[b]:
                if pred(b,c)!=1: continue
                tot+=1
                if pred(a,c)!=1: bad+=1
    trans_cons=1-bad/tot if tot else 1.0
    return {'direct_pos':dpos,'trans_recall':trec,'neg_reject':nrej,'balanced':bal,'trans_consistency':trans_cons,'triples':tot}

def main():
    checks={}; obs={}; seeds=[8501,8502,8503,8504,8505]
    runs={'order':[],'box':[],'bilinear':[],'random':[],'untrained':[]}
    t0=time.time()
    for sd in seeds:
        h=gen_hierarchy(sd)
        direct,trans,inc=pairs_for(h)
        rng=random.Random(sd+100)
        neg_train=inc[:max(20,len(inc)//2)]
        neg_test=[p for p in inc if p not in set(neg_train)][:max(20,len(inc)-len(neg_train))]
        mo=OrderModel(h['n'],seed=sd); train_order(mo,direct,neg_train)
        runs['order'].append(eval_model(mo,h,direct,trans,neg_test,'order'))
        mb=BoxModel(h['n'],seed=sd); train_box(mb,direct,neg_train)
        runs['box'].append(eval_model(mb,h,direct,trans,neg_test,'box'))
        mf=Bilinear(h['n'],seed=sd); train_bilinear(mf,direct,neg_train)
        runs['bilinear'].append(eval_model(mf,h,direct,trans,neg_test,'flat'))
        rr=random.Random(sd+200)
        runs['random'].append(eval_model(type('R',(),{'score':lambda self,a,b,rr=rr: rr.choice([-1.0,1.0])})(),h,direct,trans,neg_test,'flat'))
        mu=OrderModel(h['n'],seed=sd+999)
        runs['untrained'].append(eval_model(mu,h,direct,trans,neg_test,'order'))
    obs['elapsed_s']=round(time.time()-t0,2)
    def mean(xs): return sum(xs)/len(xs) if xs else 0
    def agg(name,keys):
        out={}
        for k in keys:
            vals=[r[k] for r in runs[name]]
            m=mean(vals); std=math.sqrt(sum((x-m)**2 for x in vals)/len(vals)) if vals else 0
            out[k]={'mean':m,'std':std,'values':vals}
        return out
    keys=['direct_pos','trans_recall','neg_reject','balanced','trans_consistency']
    obs['summary']={k:agg(k,keys) for k in runs}
    # gradient check for order and box using numerical diff of one hinge loss? simple check bilinear BCE maybe
    def loss_order():
        m=OrderModel(3,D=4,seed=1); m._g=[[0.0]*4 for _ in range(3)]
        a,b=1,0
        # construct hinge loss for pair (1,0)
        l=sum(max(0.0,0.2-(m.V[b][d]-m.V[a][d])) for d in range(4)); return l
    # use analytic vs numeric at random model
    m=OrderModel(3,D=4,seed=7); eps=1e-5; a,b=1,0; margin=0.2
    # analytic grad of positive hinge
    ga=[[0.0]*4 for _ in range(3)]
    for d in range(4):
        if m.V[b][d]-m.V[a][d]<margin: ga[b][d]-=1.0; ga[a][d]+=1.0
    ge=0.0
    for i in (a,b):
        for d in range(4):
            def L():
                return sum(max(0.0,margin-(m.V[b][k]-m.V[a][k])) for k in range(4))
            old=m.V[i][d]; m.V[i][d]=old+eps; lp=L(); m.V[i][d]=old-eps; lm=L(); m.V[i][d]=old
            num=(lp-lm)/(2*eps); ge=max(ge,abs(num-ga[i][d]))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    # checks
    def mval(arm,k): return obs['summary'][arm][k]['mean']
    checks['order_strong']=mval('order','balanced')>=0.85 and mval('order','trans_recall')>=0.85
    checks['box_strong']=mval('box','balanced')>=0.85 and mval('box','trans_recall')>=0.85
    checks['geometric_beats_bilinear']=(max(mval('order','balanced'),mval('box','balanced'))-mval('bilinear','balanced')>=0.10) or (mval('order','trans_consistency')>=0.95 and mval('bilinear','trans_consistency')<=0.80)
    checks['geometric_transitivity']=mval('order','trans_consistency')>=0.95 and mval('box','trans_consistency')>=0.95
    checks['controls_low']=all(mval(k,'balanced')<=0.65 for k in ('random','untrained'))
    checks['direct_fit']=mval('order','direct_pos')>=0.90 and mval('box','direct_pos')>=0.90
    # deterministic eval
    h=gen_hierarchy(seeds[0]); direct,trans,inc=pairs_for(h)
    mo=OrderModel(h['n'],seed=seeds[0]); train_order(mo,direct,inc[:len(inc)//2])
    rep1=eval_model(mo,h,direct,trans,inc[1:30],'order'); rep2=eval_model(mo,h,direct,trans,inc[1:30],'order')
    checks['deterministic']=rep1==rep2
    def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/box_order_hierarchy_0085.json'; ds_path.write_text(json.dumps({'seeds':seeds,'hierarchies':[gen_hierarchy(s) for s in seeds]},separators=(',',':')))
    schema={'architecture':'Order embedding v_A<=v_B coordinatewise; Box embedding lo_B<=lo_A,hi_A<=hi_B; bilinear flat baseline; transitive held-out entailment',
      'D':8,'seeds':seeds,'train':'cover edges + incomparable negatives','test':'held-out transitive ancestors + held-out negatives'}
    manifest={'version':'neurosym_v0.0085','dataset':{'path':'data/box_order_hierarchy_0085.json','sha256':sha_file(ds_path),'bytes':ds_path.stat().st_size},
      'source_sha256':sha_file(ROOT/'tools/run_box_order_bench.py'),'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'box_order_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=bool(manifest['dataset']['sha256']==sha_file(ds_path) and manifest['source_sha256']==sha_file(ROOT/'tools/run_box_order_bench.py') and manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}))
    ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0085','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'box_order_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSBO checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSBO grad',ge,'elapsed',obs['elapsed_s'])
    for arm in ('order','box','bilinear','random','untrained'):
        print(arm,{k:round(mval(arm,k),3) for k in keys})
    print('G-NS-BOX-ORDER-ENTAILMENT-0085','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
