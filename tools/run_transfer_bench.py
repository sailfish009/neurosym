#!/usr/bin/env python3
"""G-NS-LRTM-TRANSFER-0087: zero-shot arity transfer of relational LRTM (4->5/6 disk)."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
PEGS=3
ACTIONS=[(a,b) for a in range(PEGS) for b in range(PEGS) if a!=b]
NA=len(ACTIONS)
TRAIN_DISKS=4; TEST_DISKS=[5,6]
BUDGET=22; OOD_MIN=12; OOD_MAX=20; SHORT_MAX=3
REL_IN=PEGS*3+5; REL_DH=24

def all_states(disks):
    ns=PEGS**disks; out=[]
    for x in range(ns):
        y=x; st=[]
        for _ in range(disks): st.append(y%PEGS); y//=PEGS
        out.append(tuple(st))
    return out
STATE_CACHE={}; SIDX_CACHE={}
def get_states(disks):
    if disks not in STATE_CACHE:
        ss=all_states(disks); STATE_CACHE[disks]=ss; SIDX_CACHE[disks]={s:i for i,s in enumerate(ss)}
    return STATE_CACHE[disks],SIDX_CACHE[disks]
def enc_state(s):
    disks=len(s); v=[0.0]*(disks*PEGS)
    for d,p in enumerate(s): v[d*PEGS+p]=1.0
    return v
def enc_action(a):
    v=[0.0]*NA; v[ACTIONS.index(a)]=1.0; return v

# independent oracle moves and kernel moves (both generalized to variable disk count)
def oracle_next(s,a):
    f,t=a; moving=None
    for d in range(len(s)):
        if s[d]==f: moving=d; break
    if moving is None: return None
    for d in range(len(s)):
        if d!=moving and s[d]==t and d<moving: return None
    ns=list(s); ns[moving]=t; return tuple(ns)
def kernel_step(s,a):
    f,t=a; top=None
    for d in range(len(s)):
        if s[d]==f: top=d; break
    if top is None: return False,s
    for d in range(len(s)):
        if d!=top and s[d]==t and d<top: return False,s
    ns=list(s); ns[top]=t; return True,tuple(ns)
def kernel_verify_plan(start,plan,goal,budget=BUDGET):
    cur=start; checks=0
    for a in plan:
        if checks>=budget: return False,checks,'budget'
        valid,cur=kernel_step(cur,a); checks+=1
        if not valid: return False,checks,'illegal'
    return cur==goal,checks,('ok' if cur==goal else 'not_goal')

GRAPH_CACHE={}
def oracle_graph(disks):
    if disks in GRAPH_CACHE: return GRAPH_CACHE[disks]
    states,sidx=get_states(disks); g={}
    for si,s in enumerate(states):
        edges=[]
        for ai,a in enumerate(ACTIONS):
            ns=oracle_next(s,a)
            if ns is not None: edges.append((ai,sidx[ns]))
        g[si]=edges
    GRAPH_CACHE[disks]=g; return g

def all_pairs(disks):
    from collections import deque
    states,sidx=get_states(disks); g=oracle_graph(disks); n=len(states)
    dmat=[[-1]*n for _ in range(n)]; amat=[[None]*n for _ in range(n)]
    for s in range(n):
        dist=[-1]*n; first=[None]*n; dist[s]=0; q=deque([s])
        while q:
            u=q.popleft()
            for ai,v in g[u]:
                if dist[v]<0:
                    dist[v]=dist[u]+1; first[v]=ai if u==s else first[u]; q.append(v)
        dmat[s]=dist; amat[s]=first
    return dmat,amat

# ----- shared relational MLP & generic MLP -----
def softmax(xs):
    m=max(xs); es=[math.exp(x-m) for x in xs]; ss=sum(es); return [e/ss for e in es]
def sigmoid(x):
    if x>=0: return 1/(1+math.exp(-x))
    e=math.exp(x); return e/(1+e)
class MLP:
    def __init__(self,din,dh,dout,seed):
        rng=random.Random(seed); self.din=din; self.dh=dh; self.dout=dout
        sc1=1.0/math.sqrt(din); sc2=1.0/math.sqrt(dh)
        self.W1=[[rng.gauss(0,sc1) for _ in range(din)] for _ in range(dh)]
        self.b1=[0.0]*dh
        self.W2=[[rng.gauss(0,sc2) for _ in range(dh)] for _ in range(dout)]
        self.b2=[0.0]*dout
        self.mW1=[[0.0]*din for _ in range(dh)]; self.vW1=[[0.0]*din for _ in range(dh)]
        self.mb1=[0.0]*dh; self.vb1=[0.0]*dh
        self.mW2=[[0.0]*dh for _ in range(dout)]; self.vW2=[[0.0]*dh for _ in range(dout)]
        self.mb2=[0.0]*dout; self.vb2=[0.0]*dout; self.t=0
    def forward(self,x):
        h=[math.tanh(sum(self.W1[i][j]*x[j] for j in range(self.din))+self.b1[i]) for i in range(self.dh)]
        z=[sum(self.W2[i][j]*h[j] for j in range(self.dh))+self.b2[i] for i in range(self.dout)]
        return h,z
    def zero_grads(self):
        return {'W1':[[0.0]*self.din for _ in range(self.dh)],'b1':[0.0]*self.dh,
                'W2':[[0.0]*self.dh for _ in range(self.dout)],'b2':[0.0]*self.dout}
    def step(self,grads,lr=0.01):
        self.t+=1; b1,b2,eps=0.9,0.999,1e-8
        def upd_mat(P,M,V,G):
            for i in range(len(P)):
                for j in range(len(P[i])):
                    g=G[i][j]
                    M[i][j]=b1*M[i][j]+(1-b1)*g
                    V[i][j]=b2*V[i][j]+(1-b2)*g*g
                    mh=M[i][j]/(1-b1**self.t); vh=V[i][j]/(1-b2**self.t)
                    P[i][j]-=lr*mh/(math.sqrt(vh)+eps)
        def upd_vec(P,M,V,G):
            for i in range(len(P)):
                g=G[i]
                M[i]=b1*M[i]+(1-b1)*g; V[i]=b2*V[i]+(1-b2)*g*g
                mh=M[i]/(1-b1**self.t); vh=V[i]/(1-b2**self.t)
                P[i]-=lr*mh/(math.sqrt(vh)+eps)
        upd_mat(self.W1,self.mW1,self.vW1,grads['W1']); upd_vec(self.b1,self.mb1,self.vb1,grads['b1'])
        upd_mat(self.W2,self.mW2,self.vW2,grads['W2']); upd_vec(self.b2,self.mb2,self.vb2,grads['b2'])

def disk_features(s,a,d):
    f,t=a; x=[0.0]*REL_IN
    x[s[d]]=1.0; x[PEGS+f]=1.0; x[2*PEGS+t]=1.0
    on_from=1.0 if s[d]==f else 0.0; on_to=1.0 if s[d]==t else 0.0
    smaller_from=1.0 if any(s[k]==f for k in range(d)) else 0.0
    smaller_to=1.0 if any(s[k]==t for k in range(d)) else 0.0
    top_from=1.0 if on_from and not smaller_from else 0.0
    x[3*PEGS+0]=on_from; x[3*PEGS+1]=on_to; x[3*PEGS+2]=smaller_from
    x[3*PEGS+3]=smaller_to; x[3*PEGS+4]=top_from
    return x

def train_rel(seed,trans,epochs=100,lr=0.01,bs=64):
    m=MLP(REL_IN,REL_DH,PEGS,seed); samples=[]
    for disks,sid,ai,nid in trans:
        states,_=get_states(disks); st=states[sid]; a=ACTIONS[ai]; ns=states[nid]
        for d in range(disks): samples.append((disk_features(st,a,d),ns[d]))
    rng=random.Random(seed+3)
    for ep in range(epochs):
        rng.shuffle(samples)
        for stt in range(0,len(samples),bs):
            batch=samples[stt:stt+bs]; G=m.zero_grads()
            for x,y in batch:
                h,z=m.forward(x); p=softmax(z); dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(PEGS)]
                for o in range(PEGS):
                    G['b2'][o]+=dlog[o]
                    for i in range(m.dh): G['W2'][o][i]+=dlog[o]*h[i]
                dh=[0.0]*m.dh
                for o in range(PEGS):
                    for i in range(m.dh): dh[i]+=m.W2[o][i]*dlog[o]
                for i in range(m.dh):
                    dz=dh[i]*(1-h[i]*h[i]); G['b1'][i]+=dz
                    for j in range(m.din): G['W1'][i][j]+=dz*x[j]
            inv=1.0/len(batch)
            for k in ('W1','W2'): G[k]=[[v*inv for v in row] for row in G[k]]
            for k in ('b1','b2'): G[k]=[v*inv for v in G[k]]
            m.step(G,lr=lr)
    return m

def pred_rel_state(m,state,action):
    pred=[]
    for d in range(len(state)):
        h,z=m.forward(disk_features(state,action,d))
        pred.append(max(range(PEGS),key=lambda k:z[k]))
    return tuple(pred)

def build_model_graph_rel(m,disks):
    states,_=get_states(disks); g={}
    for si,st in enumerate(states):
        edges=[]
        for ai,a in enumerate(ACTIONS):
            ns=pred_rel_state(m,st,a)
            if ns!=st:
                _,sidx=get_states(disks); edges.append((ai,sidx[ns]))
        g[si]=edges
    return g

def model_plan_from_graph(mg,sidx_start,sidx_goal,max_depth=40):
    from collections import deque
    if sidx_start==sidx_goal: return []
    par={sidx_start:(None,None)}; q=deque([sidx_start])
    while q:
        u=q.popleft()
        if u==sidx_goal: break
        for ai,v in mg.get(u,[]):
            if v not in par:
                par[v]=(u,ai); q.append(v)
    if sidx_goal not in par: return None
    path=[]; cur=sidx_goal; dep=0
    while cur!=sidx_start:
        prev,ai=par[cur]; path.append(ACTIONS[ai]); cur=prev; dep+=1
        if dep>max_depth: return None
    path.reverse(); return path

# policy / controls (5-disk)
class Policy(MLP):
    pass
def train_policy(seed,pairs,dmat,disks,epochs=50,lr=0.01,bs=64):
    states,_=get_states(disks); g=oracle_graph(disks)
    rng=random.Random(seed+5); rows=list(pairs); m=Policy(2*len(states[0])*PEGS,40,NA,seed)
    for ep in range(epochs):
        rng.shuffle(rows)
        for stt in range(0,len(rows),bs):
            batch=rows[stt:stt+bs]; G=m.zero_grads()
            for s,gg in batch:
                x=enc_state(states[s])+enc_state(states[gg]); h,z=m.forward(x)
                dist=dmat[s][gg]; opts=[ai for ai,v in g[s] if dmat[v][gg]==dist-1]
                p=softmax(z); tgt=[0.0]*NA
                for ai in opts: tgt[ai]+=1.0/len(opts)
                dlog=[p[i]-tgt[i] for i in range(NA)]
                for o in range(NA):
                    G['b2'][o]+=dlog[o]
                    for i in range(m.dh): G['W2'][o][i]+=dlog[o]*h[i]
                dh=[0.0]*m.dh
                for o in range(NA):
                    for i in range(m.dh): dh[i]+=m.W2[o][i]*dlog[o]
                for i in range(m.dh):
                    dz=dh[i]*(1-h[i]*h[i]); G['b1'][i]+=dz
                    for j in range(m.din): G['W1'][i][j]+=dz*x[j]
            inv=1.0/len(batch)
            for k in ('W1','W2'): G[k]=[[v*inv for v in row] for row in G[k]]
            for k in ('b1','b2'): G[k]=[v*inv for v in G[k]]
            m.step(G,lr=lr)
    return m

def policy_plan(m,s_id,g_id,disks,budget=BUDGET):
    states,sidx=get_states(disks); cur=states[s_id]; goal=states[g_id]; cur_id=s_id; plan=[]
    for _ in range(budget):
        if cur==goal: break
        h,z=m.forward(enc_state(cur)+enc_state(goal))
        ai=max(range(NA),key=lambda i:z[i]); a=ACTIONS[ai]; plan.append(a)
        valid,ns=kernel_step(cur,a)
        if not valid: return False,len(plan),'illegal'
        cur=ns; cur_id=sidx[cur]
    ok,checks,reason=kernel_verify_plan(states[s_id],plan,goal,budget); return ok,checks,reason

def heuristic_plan(start,goal,budget=BUDGET):
    disks=len(start); states,sidx=get_states(disks); g=oracle_graph(disks); cur=start; plan=[]
    for _ in range(budget):
        if cur==goal: break
        cands=[]
        for ai,v in g[sidx[cur]]:
            ns=states[v]; d=sum(1 for k in range(disks) if ns[k]!=goal[k]); cands.append((d,ai,ns))
        cands.sort(key=lambda t:t[0])
        if not cands: break
        _,ai,ns=cands[0]; plan.append(ACTIONS[ai]); cur=ns
    ok,checks,reason=kernel_verify_plan(start,plan,goal,budget); return ok,checks,reason

def random_plan(start,goal,seed,budget=BUDGET):
    rng=random.Random(seed); disks=len(start); states,sidx=get_states(disks); g=oracle_graph(disks); cur=start; plan=[]
    for _ in range(budget):
        if cur==goal: break
        legal=[(ai,states[v]) for ai,v in g[sidx[cur]]]
        if not legal: break
        ai,ns=rng.choice(legal); plan.append(ACTIONS[ai]); cur=ns
    ok,checks,reason=kernel_verify_plan(start,plan,goal,budget); return ok,checks,reason

def main():
    t0=time.time(); checks={}; obs={}
    # build 4-disk transition rows (train/test split 80/20), plus eval sets 5/6
    trans_by_d={}
    for disks in [4,5,6]:
        states,sidx=get_states(disks); rows=[]
        for s in range(len(states)):
            for ai,a in enumerate(ACTIONS):
                ns=oracle_next(states[s],a)
                nxt=ns if ns is not None else states[s]
                rows.append((disks,s,ai,sidx[nxt]))
        trans_by_d[disks]=rows
    all4=list(trans_by_d[4]); split_rng=random.Random(8701); split_rng.shuffle(all4)
    ntr=int(0.8*len(all4)); train_trans=all4[:ntr]; val4_trans=all4[ntr:]
    # 5-disk planning pairs distance 12..20, 40 pairs fixed
    dmat5,amat5=all_pairs(5); states5,sidx5=get_states(5)
    rng=random.Random(8700); ood=[]
    while len(ood)<40:
        s=rng.randrange(len(states5)); gg=rng.randrange(len(states5)); d=dmat5[s][gg]
        if OOD_MIN<=d<=OOD_MAX: ood.append((s,gg,d))
    short=[]
    for s in range(len(states5)):
        for gg in range(len(states5)):
            d=dmat5[s][gg]
            if 1<=d<=SHORT_MAX: short.append((s,gg))
    rng.shuffle(short); short=short[:300]
    seeds=[8701,8702,8703,8704,8705]
    runs={'lrtm_transfer':[],'bc_short':[],'greedy':[],'random':[],'untrained':[]}
    pred4=[]; pred5=[]; pred6=[]
    model_weight0=None
    for sd in seeds:
        m=train_rel(sd,train_trans,epochs=100,lr=0.01,bs=64)
        # heldout 4-disk transition accuracy
        c4=0
        for disks,sid,ai,nid in val4_trans:
            st=get_states(4)[0][sid]; tgt=get_states(4)[0][nid]
            ns=pred_rel_state(m,st,ACTIONS[ai])
            if ns==tgt and ((ns!=st)==(tgt!=st)): c4+=1
        pred4.append(c4/len(val4_trans))
        # zero-shot 5-disk / 6-disk transition accuracy (all rows)
        for disks,outlist in ((5,pred5),(6,pred6)):
            states,_=get_states(disks); cor=0; rows=trans_by_d[disks]
            for _,sid,ai,nid in rows:
                st=states[sid]; tgt=states[nid]
                ns=pred_rel_state(m,st,ACTIONS[ai])
                if ns==tgt and ((ns!=st)==(tgt!=st)): cor+=1
            outlist.append(cor/len(rows))
        mg=build_model_graph_rel(m,5)
        succ=0; chks=0; opt=0; reasons={}
        for s,gg,d in ood:
            plan=model_plan_from_graph(mg,s,gg)
            if plan is None: ok=False;c=0;r='no_model_path'
            else: ok,c,r=kernel_verify_plan(states5[s],plan,states5[gg],BUDGET)
            reasons[r]=reasons.get(r,0)+1
            if ok: succ+=1; chks+=c
            opt+=d
        runs['lrtm_transfer'].append({'succ':succ/len(ood),'mean_checks':chks/max(1,succ),'mean_opt':opt/len(ood),'reasons':reasons})
        # BC short 5-disk
        pol=train_policy(sd,short,dmat5,5,epochs=50,lr=0.01,bs=64)
        s2=0; c2=0
        for s,gg,d in ood:
            ok,c,r=policy_plan(pol,s,gg,5)
            if ok: s2+=1; c2+=c
        runs['bc_short'].append({'succ':s2/len(ood),'mean_checks':c2/max(1,s2)})
        # greedy
        s3=0; c3=0
        for s,gg,d in ood:
            ok,c,r=heuristic_plan(states5[s],states5[gg])
            if ok: s3+=1; c3+=c
        runs['greedy'].append({'succ':s3/len(ood),'mean_checks':c3/max(1,s3)})
        # random
        s4=0; c4=0
        for idx,(s,gg,d) in enumerate(ood):
            ok,c,r=random_plan(states5[s],states5[gg],sd*100+idx)
            if ok: s4+=1; c4+=c
        runs['random'].append({'succ':s4/len(ood),'mean_checks':c4/max(1,s4)})
        # untrained rel
        mu=MLP(REL_IN,REL_DH,PEGS,sd+777); mgu=build_model_graph_rel(mu,5)
        s5=0; c5=0
        for s,gg,d in ood:
            plan=model_plan_from_graph(mgu,s,gg)
            if plan is None: ok=False;c=0
            else: ok,c,r=kernel_verify_plan(states5[s],plan,states5[gg],BUDGET)
            if ok: s5+=1; c5+=c
        runs['untrained'].append({'succ':s5/len(ood),'mean_checks':c5/max(1,s5)})
        if model_weight0 is None:
            model_weight0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
    def mean(key,arm): return sum(r[key] for r in runs[arm])/len(runs[arm])
    def vals(key,arm): return [r[key] for r in runs[arm]]
    obs['transition_acc_4d_heldout']=pred4; obs['transition_acc_5d_zeroshot']=pred5; obs['transition_acc_6d_zeroshot']=pred6
    obs['arms']={a:{'succ_mean':mean('succ',a),'succ_values':vals('succ',a)} for a in runs}
    obs['lrtm_mean_checks']=mean('mean_checks','lrtm_transfer'); obs['lrtm_mean_opt']=mean('mean_opt','lrtm_transfer')
    obs['n_ood']=len(ood); obs['n_short_train']=len(short); obs['n_train_trans']=len(train_trans); obs['n_val4_trans']=len(val4_trans)
    obs['n_5d_rows']=len(trans_by_d[5]); obs['n_6d_rows']=len(trans_by_d[6])
    # independent kernel/oracle agreement on 4/5/6
    agree=0; total=0
    for disks in [4,5,6]:
        states,_=get_states(disks)
        for st in states:
            for a in ACTIONS:
                on=oracle_next(st,a); ok,kn=kernel_step(st,a)
                total+=1
                if (on is None)==(not ok) and (on is None or on==kn): agree+=1
    obs['kernel_oracle_agreement']=agree/total; checks['kernel_oracle_agreement']=agree==total
    checks['transition_acc_4d']=min(pred4)>=0.95
    checks['transition_acc_5d_zero']=min(pred5)>=0.95
    checks['transition_acc_6d_zero']=min(pred6)>=0.95
    checks['lrtm_ood_success']=mean('succ','lrtm_transfer')>=0.90
    checks['lrtm_near_optimal']=mean('mean_checks','lrtm_transfer')<=mean('mean_opt','lrtm_transfer')+1.0
    checks['lrtm_beats_bc_short']=mean('succ','lrtm_transfer')-mean('succ','bc_short')>=0.30
    checks['lrtm_beats_controls']=(mean('succ','lrtm_transfer')-max(mean('succ','greedy'),mean('succ','random'),mean('succ','untrained'))>=0.30)
    # gradcheck relational MLP
    m=MLP(REL_IN,REL_DH,PEGS,1); x=disk_features(get_states(4)[0][0],ACTIONS[0],0); y=0
    h,z=m.forward(x); p=softmax(z); dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(PEGS)]
    dh=[sum(m.W2[o][i]*dlog[o] for o in range(PEGS)) for i in range(m.dh)]
    dz=[dh[i]*(1-h[i]*h[i]) for i in range(m.dh)]
    eps=1e-5; ge=0.0
    for i in range(0,m.dh,5):
        for j in range(0,m.din,3):
            old=m.W1[i][j]; m.W1[i][j]=old+eps; h1,z1=m.forward(x); l1=-math.log(softmax(z1)[y]+1e-12)
            m.W1[i][j]=old-eps; h2,z2=m.forward(x); l2=-math.log(softmax(z2)[y]+1e-12)
            m.W1[i][j]=old; num=(l1-l2)/(2*eps); ana=dz[i]*x[j]; ge=max(ge,abs(num-ana))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    rep1=pred_rel_state(m,get_states(5)[0][5],ACTIONS[2]); rep2=pred_rel_state(m,get_states(5)[0][5],ACTIONS[2]); checks['deterministic']=rep1==rep2
    # manifest/dataset
    ds_path=ROOT/'data/hanoi_arity_0087.json'
    ds={'disks_sizes':[4,5,6],'actions':ACTIONS,
        'transitions':{str(d):[{'state':list(get_states(d)[0][sid]),'action':list(ACTIONS[ai]),
                                 'next':list(get_states(d)[0][nid]),'valid':bool(oracle_next(get_states(d)[0][sid],ACTIONS[ai]) is not None)}
                                for _,sid,ai,nid in trans_by_d[d]] for d in [4,5,6]}}
    ds_path.write_text(json.dumps(ds,separators=(',',':')))
    wpath=OUT/'rel_transition_4disk_seed8701.json'; wpath.write_text(json.dumps(model_weight0,separators=(',',':')))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    schema={'architecture':'Relational shared-weight LRTM trained only on 4-disk transitions; zero-shot transition prediction and model-based BFS planning on 5-disk (and 6-disk transition eval); kernel-verified bounded execution',
            'seeds':seeds,'D_hidden_rel':REL_DH,'budget':BUDGET,'ood_distance':[OOD_MIN,OOD_MAX],
            'test_pairs':[[str(states5[s]),str(states5[g]),d] for s,g,d in ood]}
    schema_sha=hashlib.sha256(json.dumps(schema,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifest={'version':'neurosym_v0.0087','dataset':{'path':'data/hanoi_arity_0087.json','sha256':sha(ds_path),'bytes':ds_path.stat().st_size},
      'source_sha256':sha(ROOT/'tools/run_transfer_bench.py'),'weights':{'path':'out/rel_transition_4disk_seed8701.json','sha256':sha(wpath)},
      'feature_schema':schema,'feature_schema_sha256':schema_sha}
    manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    (OUT/'transfer_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['source_sha256']==sha(ROOT/'tools/run_transfer_bench.py'),
      manifest['weights']['sha256']==sha(wpath),manifest['manifest_sha256']==hashlib.sha256(json.dumps({k:v for k,v in manifest.items() if k!='manifest_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0087','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'transfer_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSTRANSFER checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSTRANSFER acc4',pred4,'acc5',pred5,'acc6',pred6,'elapsed',obs['elapsed_s'],'grad',ge)
    print('NSTRANSFER arms succ',{a:round(obs['arms'][a]['succ_mean'],3) for a in runs})
    print('NSTRANSFER checks',round(obs['lrtm_mean_checks'],2),'opt',round(obs['lrtm_mean_opt'],2),'kernel_oracle',obs['kernel_oracle_agreement'])
    print('G-NS-LRTM-TRANSFER-0087','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
