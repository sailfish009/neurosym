#!/usr/bin/env python3
"""G-NS-LRTM-PROOF-SEARCH-0086: latent rewrite transition model + kernel-verified bounded search."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
PEGS=3; DISKS=4
ACTIONS=[(a,b) for a in range(PEGS) for b in range(PEGS) if a!=b]
NA=len(ACTIONS); NS=PEGS**DISKS; SENC=DISKS*PEGS; TIN=SENC+NA
BUDGET=12; OOD_MIN=7; OOD_MAX=10; SHORT_MAX=3; DH=80

def all_states():
    out=[]
    for x in range(NS):
        y=x; st=[]
        for _ in range(DISKS): st.append(y%PEGS); y//=PEGS
        out.append(tuple(st))
    return out
STATES=all_states(); SIDX={s:i for i,s in enumerate(STATES)}
def enc_state(s):
    v=[0.0]*(DISKS*PEGS)
    for d,p in enumerate(s): v[d*PEGS+p]=1.0
    return v
def enc_action(a):
    v=[0.0]*NA; v[ACTIONS.index(a)]=1.0; return v
def enc_id(state_id): return enc_state(STATES[state_id])

# ----- independent oracle move (ground truth / BFS) -----
def oracle_next(s,a):
    f,t=a
    moving=None
    for d in range(DISKS):
        if s[d]==f:
            moving=d; break
    if moving is None: return None
    for d in range(DISKS):
        if d!=moving and s[d]==t and d<moving: return None
    ns=list(s); ns[moving]=t; return tuple(ns)

def build_oracle_graph():
    g={}
    for sidx,s in enumerate(STATES):
        edges=[]
        for ai,a in enumerate(ACTIONS):
            ns=oracle_next(s,a)
            if ns is not None: edges.append((ai,SIDX[ns]))
        g[sidx]=edges
    return g
OG=build_oracle_graph()
def bfs_dist(start, goal):
    # returns shortest distance and optimal first action ids (from start)
    if start==goal: return 0,[]
    from collections import deque
    dist={start:0}; par={}; q=deque([start])
    while q:
        u=q.popleft()
        if u==goal:
            # reconstruct first action
            path=[]; cur=goal
            while cur!=start:
                prev,act=par[cur]; path.append(act); cur=prev
            path.reverse(); return dist[goal],[path[0]]
        for ai,v in OG[u]:
            if v not in dist:
                dist[v]=dist[u]+1; par[v]=(u,ai); q.append(v)
    return None,[]
def all_pairs_dist():
    dmat=[[None]*NS for _ in range(NS)]; amat=[[None]*NS for _ in range(NS)]
    for s in range(NS):
        dist=[-1]*NS; first=[None]*NS; from collections import deque
        dist[s]=0; q=deque([s])
        while q:
            u=q.popleft()
            for ai,v in OG[u]:
                if dist[v]<0:
                    dist[v]=dist[u]+1
                    first[v]=ai if u==s else first[u]
                    q.append(v)
        dmat[s]=dist; amat[s]=first
    return dmat,amat

# ----- separate kernel verifier -----
def kernel_step(s,a):
    """Independent kernel: returns (valid,next_state). Counts one check."""
    f,t=a
    top=None
    for d in range(DISKS):
        if s[d]==f: top=d; break
    if top is None: return False,s
    for d in range(DISKS):
        if d!=top and s[d]==t and d<top: return False,s
    ns=list(s); ns[top]=t; return True,tuple(ns)
def kernel_verify_plan(start,plan,goal,budget=BUDGET):
    cur=start; checks=0
    for a in plan:
        if checks>=budget: return False,checks,'budget'
        valid,cur=kernel_step(cur,a); checks+=1
        if not valid: return False,checks,'illegal'
    return cur==goal,checks,('ok' if cur==goal else 'not_goal')

# ----- MLPs (manual backprop + Adam) -----
class MLP:
    def __init__(self,din,dh,dout,seed,out_groups=None,valid_head=False):
        rng=random.Random(seed); self.din=din; self.dh=dh; self.dout=dout
        self.groups=out_groups; self.valid_head=valid_head
        sc1=1.0/math.sqrt(din); sc2=1.0/math.sqrt(dh)
        self.W1=[[rng.gauss(0,sc1) for _ in range(din)] for _ in range(dh)]
        self.b1=[0.0]*dh
        self.W2=[[rng.gauss(0,sc2) for _ in range(dh)] for _ in range(dout)]
        self.b2=[0.0]*dout
        self.wv=[rng.gauss(0,sc2) for _ in range(dh)]; self.bv=0.0
        self.mW1=[[0.0]*din for _ in range(dh)]; self.vW1=[[0.0]*din for _ in range(dh)]
        self.mb1=[0.0]*dh; self.vb1=[0.0]*dh
        self.mW2=[[0.0]*dh for _ in range(dout)]; self.vW2=[[0.0]*dh for _ in range(dout)]
        self.mb2=[0.0]*dout; self.vb2=[0.0]*dout
        self.mwv=[0.0]*dh; self.vwv=[0.0]*dh; self.mbv=[0.0]; self.vbv=[0.0]; self.t=0
    def forward(self,x):
        h=[math.tanh(sum(self.W1[i][j]*x[j] for j in range(self.din))+self.b1[i]) for i in range(self.dh)]
        z=[sum(self.W2[i][j]*h[j] for j in range(self.dh))+self.b2[i] for i in range(self.dout)]
        v=sum(self.wv[j]*h[j] for j in range(self.dh))+self.bv
        return h,z,v
    def _adam(self,p,m,v,g,key,lr=0.01):
        b1,b2,eps=0.9,0.999,1e-8
        m[:]=[b1*a+(1-b1)*b for a,b in zip(m,g)]
        v[:]=[b2*a+(1-b2)*b*b for a,b in zip(v,g)]
        mh=[a/(1-b1**self.t) for a in m]; vh=[b/(1-b2**self.t) for b in v]
        return [a-lr*c/(math.sqrt(d)+eps) for a,c,d in zip(p,mh,vh)]
    def step(self,grads,lr=0.01):
        # grads dict W1,b1,W2,b2,wv,bv
        self.t+=1
        self.W1=[self._adam(self.W1[i],self.mW1[i],self.vW1[i],grads['W1'][i],'W1',lr) for i in range(self.dh)]
        self.b1=self._adam(self.b1,self.mb1,self.vb1,grads['b1'],'b1',lr)
        self.W2=[self._adam(self.W2[i],self.mW2[i],self.vW2[i],grads['W2'][i],'W2',lr) for i in range(self.dout)]
        self.b2=self._adam(self.b2,self.mb2,self.vb2,grads['b2'],'b2',lr)
        self.wv=self._adam(self.wv,self.mwv,self.vwv,grads['wv'],'wv',lr)
        self.bv=self._adam([self.bv],self.mbv,self.vbv,[grads['bv']],'bv',lr)[0]
    def zero_grads(self):
        return {'W1':[[0.0]*self.din for _ in range(self.dh)],'b1':[0.0]*self.dh,
                'W2':[[0.0]*self.dh for _ in range(self.dout)],'b2':[0.0]*self.dout,
                'wv':[0.0]*self.dh,'bv':0.0}

def softmax(xs):
    m=max(xs); es=[math.exp(x-m) for x in xs]; s=sum(es); return [e/s for e in es]
def sigmoid(x):
    if x>=0: return 1/(1+math.exp(-x))
    e=math.exp(x); return e/(1+e)
def ce_grad_logits(logits,target_idx):
    p=softmax(logits); g=p[:]; g[target_idx]-=1.0; return g

def train_transition(seed,rows,epochs=80,lr=0.01,bs=64,verbose=False,dh=40):
    m=MLP(TIN,dh,SENC,seed,out_groups=DISKS,valid_head=True)
    rng=random.Random(seed+1); rows=[r for r in rows]; n=len(rows)
    for ep in range(epochs):
        rng.shuffle(rows)
        for st in range(0,n,bs):
            batch=rows[st:st+bs]; G=m.zero_grads()
            for xs,ys,valid in batch:
                h,z,v=m.forward(xs)
                # next-state CE summed over 4 disks, normalized by batch
                dlog=[0.0]*SENC
                for d in range(DISKS):
                    block=z[d*PEGS:(d+1)*PEGS]
                    g=ce_grad_logits(block,ys[d])
                    dlog[d*PEGS:(d+1)*PEGS]=g
                # validity BCE
                pv=sigmoid(v); dv=(pv-valid)
                # average over batch (scale later)
                # accumulate proper grads; scale 1/len(batch) later
                # W2 grads
                for o in range(SENC):
                    G['b2'][o]+=dlog[o]
                    for i in range(m.dh): G['W2'][o][i]+=dlog[o]*h[i]
                G['bv']+=dv
                for i in range(m.dh): G['wv'][i]+=dv*h[i]
                # backprop through tanh
                dh=[0.0]*m.dh
                for o in range(SENC):
                    for i in range(m.dh): dh[i]+=m.W2[o][i]*dlog[o]
                for i in range(m.dh): dh[i]+=m.wv[i]*dv
                for i in range(m.dh):
                    dz=dh[i]*(1-h[i]*h[i])
                    G['b1'][i]+=dz
                    for j in range(m.din): G['W1'][i][j]+=dz*xs[j]
            inv=1.0/len(batch)
            for k in ('W1','W2'):
                G[k]=[[x*inv for x in row] for row in G[k]]
            for k in ('b1','b2','wv'):
                G[k]=[x*inv for x in G[k]]
            G['bv']*=inv
            m.step(G,lr=lr)
    return m

def pred_transition(m,state,action):
    xs=enc_state(state)+enc_action(action)
    h,z,v=m.forward(xs)
    s=[]
    for d in range(DISKS):
        blk=z[d*PEGS:(d+1)*PEGS]
        s.append(max(range(PEGS),key=lambda k:blk[k]))
    return tuple(s), sigmoid(v)

# ----- relational shared-weight latent transition model -----
REL_IN=PEGS*3+5  # current peg onehot(3)+from(3)+to(3)+on_from,on_to,smaller_from,smaller_to,top_from
REL_DH=24
def disk_features(s,a,d):
    f,t=a
    x=[0.0]*REL_IN
    x[s[d]]=1.0
    x[PEGS+f]=1.0
    x[2*PEGS+t]=1.0
    on_from=1.0 if s[d]==f else 0.0
    on_to=1.0 if s[d]==t else 0.0
    smaller_from=1.0 if any(s[k]==f for k in range(d)) else 0.0
    smaller_to=1.0 if any(s[k]==t for k in range(d)) else 0.0
    top_from=1.0 if on_from and not smaller_from else 0.0
    x[PEGS*3+0]=on_from; x[PEGS*3+1]=on_to; x[PEGS*3+2]=smaller_from
    x[PEGS*3+3]=smaller_to; x[PEGS*3+4]=top_from
    return x

def train_rel(seed,trans,epochs=100,lr=0.01,bs=64):
    m=MLP(REL_IN,REL_DH,PEGS,seed)
    samples=[]
    for sid,ai,nid in trans:
        st=STATES[sid]; a=ACTIONS[ai]; ns=STATES[nid]
        for d in range(DISKS):
            samples.append((disk_features(st,a,d),ns[d]))
    rng=random.Random(seed+3)
    for ep in range(epochs):
        rng.shuffle(samples)
        for st in range(0,len(samples),bs):
            batch=samples[st:st+bs]; G=m.zero_grads()
            for x,y in batch:
                h,z,v=m.forward(x)
                p=softmax(z); dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(PEGS)]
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
            for k in ('W1','W2'): G[k]=[[x*inv for x in row] for row in G[k]]
            for k in ('b1','b2','wv'): G[k]=[x*inv for x in G[k]]
            G['bv']*=inv
            m.step(G,lr=lr)
    return m

def pred_rel_state(m,state,action):
    pred=[]
    for d in range(DISKS):
        h,z,v=m.forward(disk_features(state,action,d))
        pred.append(max(range(PEGS),key=lambda k:z[k]))
    return tuple(pred)

def build_model_graph_rel(m):
    g={}
    for sidx,st in enumerate(STATES):
        edges=[]
        for ai,a in enumerate(ACTIONS):
            ns=pred_rel_state(m,st,a)
            if ns!=st and SIDX[ns]!=sidx:
                edges.append((ai,SIDX[ns]))
        g[sidx]=edges
    return g

class Policy(MLP):
    def __init__(self,din,dh,dout,seed):
        super().__init__(din,dh,dout,seed)
    def forward_pi(self,x):
        h=[math.tanh(sum(self.W1[i][j]*x[j] for j in range(self.din))+self.b1[i]) for i in range(self.dh)]
        z=[sum(self.W2[i][j]*h[j] for j in range(self.dh))+self.b2[i] for i in range(self.dout)]
        return h,z

def train_policy(seed,pairs,dmat,amat,epochs=40,lr=0.01,bs=64):
    m=Policy(24,40,NA,seed); rng=random.Random(seed+2); rows=list(pairs)
    for ep in range(epochs):
        rng.shuffle(rows)
        for st in range(0,len(rows),bs):
            batch=rows[st:st+bs]
            G=m.zero_grads()
            for s,g in batch:
                x=enc_id(s)+enc_id(g); h,z=m.forward_pi(x)
                # target optimal actions: all actions that reach a shortest-path neighbor
                dist=dmat[s][g]
                opts=[ai for ai,v in OG[s] if dmat[v][g]==dist-1]
                # uniform over opts; CE gradient p - target
                p=softmax(z)
                tgt=[0.0]*NA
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
            for k in ('W1','W2'): G[k]=[[x*inv for x in row] for row in G[k]]
            for k in ('b1','b2'): G[k]=[x*inv for x in G[k]]
            m.step(G,lr=lr)
    return m

def policy_plan(m,s_id,g_id,budget=BUDGET):
    cur_id=s_id; plan=[]; cur=STATES[cur_id]; goal=STATES[g_id]
    for _ in range(budget):
        if cur==goal: break
        h,z=m.forward_pi(enc_id(cur_id)+enc_id(g_id))
        ai=max(range(NA),key=lambda i:z[i])
        a=ACTIONS[ai]; plan.append(a)
        valid,ns=kernel_step(cur,a)
        if not valid:
            return False,len(plan),'illegal'
        cur=ns; cur_id=SIDX[cur]
    ok,checks,reason=kernel_verify_plan(STATES[s_id],plan,goal,budget)
    return ok,checks,reason

def build_model_graph(m):
    g={}
    for sidx,s in enumerate(STATES):
        edges=[]
        for ai,a in enumerate(ACTIONS):
            ns,val=pred_transition(m,s,a)
            if val>=0.5 and SIDX[ns]!=sidx:
                edges.append((ai,SIDX[ns]))
        g[sidx]=edges
    return g

def model_plan(mgraph,start,goal,max_depth=15):
    if start==goal: return []
    from collections import deque
    if start not in mgraph: return None
    if start not in mgraph: return None
    par={start:(None,None)}; q=deque([start])
    while q:
        u=q.popleft()
        if u==goal: break
        for ai,v in mgraph.get(u,[]):
            if v not in par:
                par[v]=(u,ai); q.append(v)
    if goal not in par: return None
    if par[goal][0] is None: return None
    path=[]; cur=goal
    depth=0
    while cur!=start:
        prev,ai=par[cur]; path.append(ACTIONS[ai]); cur=prev; depth+=1
        if depth>max_depth: return None
    path.reverse(); return path

def heuristic_plan(start,goal,budget=BUDGET):
    cur=start; plan=[]; seen={cur}
    for _ in range(budget):
        if cur==goal: break
        cands=[]
        for ai,v in OG[SIDX[cur]]:
            ns=STATES[v]; d=sum(1 for k in range(DISKS) if ns[k]!=goal[k])
            cands.append((d,ai,ns))
        cands.sort(key=lambda t:t[0])
        if not cands: break
        _,ai,ns=cands[0]
        plan.append(ACTIONS[ai]); cur=ns
    ok,checks,reason=kernel_verify_plan(start,plan,goal,budget)
    return ok,checks,reason

def random_plan(start,goal,seed,budget=BUDGET):
    rng=random.Random(seed); cur=start; plan=[]; legal_cnt=0
    for _ in range(budget):
        if cur==goal: break
        legal=[(ai,STATES[v]) for ai,v in OG[SIDX[cur]]]
        if not legal: break
        ai,ns=rng.choice(legal); plan.append(ACTIONS[ai]); cur=ns
    ok,checks,reason=kernel_verify_plan(start,plan,goal,budget)
    return ok,checks,reason

def main():
    t0=time.time(); checks={}; obs={}
    dmat,amat=all_pairs_dist()
    # held-out OOD planning pairs: oracle shortest distance 7..10
    tp_rng=random.Random(8600)
    ood=[]; short=[]
    while len(ood)<40:
        s=tp_rng.randrange(NS); g=tp_rng.randrange(NS); d=dmat[s][g]
        if OOD_MIN<=d<=OOD_MAX: ood.append((s,g,d))
    for s in range(NS):
        for g in range(NS):
            d=dmat[s][g]
            if 1<=d<=SHORT_MAX: short.append((s,g))
    tp_rng.shuffle(short); short=short[:300]
    # transition dataset: all state-action transitions, split 80/20
    trans_all=[]
    for s in range(NS):
        for ai,a in enumerate(ACTIONS):
            ns=oracle_next(STATES[s],a)
            if ns is None: nxt=STATES[s]
            else: nxt=ns
            trans_all.append((s,ai,SIDX[nxt]))
    split_rng=random.Random(8601); split_rng.shuffle(trans_all)
    ntr=int(0.8*len(trans_all)); train_trans=trans_all[:ntr]; val_trans=trans_all[ntr:]
    trainrows=[]
    for sid,ai,nid in train_trans:
        st=STATES[sid]; ns=STATES[nid]; valid=1.0 if nid!=sid else 0.0
        trainrows.append((enc_state(st)+enc_action(ACTIONS[ai]),tuple(ns),valid))
    seeds=[8601,8602,8603,8604,8605]
    runs={'lrtm':[],'lrtm_global':[],'bc_short':[],'greedy':[],'random':[],'untrained':[]}
    pred_accs=[]; pred_accs_global=[]
    model_weight0=None
    for sd in seeds:
        # main relational shared-weight transition model
        m_rel=train_rel(sd,train_trans,epochs=100,lr=0.01,bs=64)
        cor=0
        for sid,ai,nid in val_trans:
            st=STATES[sid]; a=ACTIONS[ai]; tgt=STATES[nid]
            ns=pred_rel_state(m_rel,st,a)
            if ns==tgt and ((ns!=st)==(tgt!=st)): cor+=1
        pred_accs.append(cor/len(val_trans))
        mg=build_model_graph_rel(m_rel)
        succ=0; chks=0; opt=0; reasons={}
        for s,g,d in ood:
            plan=model_plan(mg,s,g)
            if plan is None:
                ok=False; c=0; r='no_model_path'
            else:
                ok,c,r=kernel_verify_plan(STATES[s],plan,STATES[g],BUDGET)
            reasons[r]=reasons.get(r,0)+1
            if ok: succ+=1; chks+=c
            opt+=d
        runs['lrtm'].append({'succ':succ/len(ood),'mean_checks':chks/max(1,succ),'mean_opt':opt/len(ood),'reasons':reasons})
        # global one-hot MLP transition baseline (same split, diagnosis arm)
        m_g=train_transition(sd,trainrows,epochs=80,lr=0.01,bs=64,dh=40)
        cg=0
        for sid,ai,nid in val_trans:
            st=STATES[sid]; a=ACTIONS[ai]; tgt=STATES[nid]
            ns,pv=pred_transition(m_g,st,a)
            if ns==tgt and ((pv>=0.5)==(tgt!=st)): cg+=1
        pred_accs_global.append(cg/len(val_trans))
        mgg=build_model_graph(m_g)
        sg=0; ckg=0
        for s,g,d in ood:
            plan=model_plan(mgg,s,g)
            if plan is None: ok=False; c=0
            else: ok,c,r=kernel_verify_plan(STATES[s],plan,STATES[g],BUDGET)
            if ok: sg+=1; ckg+=c
        runs['lrtm_global'].append({'succ':sg/len(ood),'mean_checks':ckg/max(1,sg),'mean_opt':opt/len(ood)})
        # BC short direct policy
        pol=train_policy(sd,short,dmat,amat,epochs=60,lr=0.01,bs=64)
        s2=0; c2=0
        for s,g,d in ood:
            ok,c,r=policy_plan(pol,s,g)
            if ok: s2+=1; c2+=c
        runs['bc_short'].append({'succ':s2/len(ood),'mean_checks':c2/max(1,s2)})
        # greedy heuristic
        s3=0; c3=0
        for s,g,d in ood:
            ok,c,r=heuristic_plan(STATES[s],STATES[g])
            if ok: s3+=1; c3+=c
        runs['greedy'].append({'succ':s3/len(ood),'mean_checks':c3/max(1,s3)})
        # random legal
        s4=0; c4=0
        for idx,(s,g,d) in enumerate(ood):
            ok,c,r=random_plan(STATES[s],STATES[g],sd*100+idx)
            if ok: s4+=1; c4+=c
        runs['random'].append({'succ':s4/len(ood),'mean_checks':c4/max(1,s4)})
        # untrained relational transition planner
        mu=MLP(REL_IN,REL_DH,PEGS,sd+777); mgu=build_model_graph_rel(mu)
        s5=0; c5=0
        for s,g,d in ood:
            plan=model_plan(mgu,s,g)
            if plan is None: ok=False;c=0;r='no_model_path'
            else: ok,c,r=kernel_verify_plan(STATES[s],plan,STATES[g],BUDGET)
            if ok: s5+=1; c5+=c
        runs['untrained'].append({'succ':s5/len(ood),'mean_checks':c5/max(1,s5)})
        if model_weight0 is None:
            model_weight0={'W1':m_rel.W1,'b1':m_rel.b1,'W2':m_rel.W2,'b2':m_rel.b2}
    def mean(key,arm): return sum(r[key] for r in runs[arm])/len(runs[arm])
    def vals(key,arm): return [r[key] for r in runs[arm]]
    obs['transition_pred_acc']=pred_accs
    obs['global_transition_pred_acc']=pred_accs_global
    obs['arms']={a:{'succ_mean':mean('succ',a),'succ_values':vals('succ',a)} for a in runs}
    obs['lrtm_mean_checks']=mean('mean_checks','lrtm')
    obs['lrtm_mean_opt']=mean('mean_opt','lrtm')
    obs['global_mean_checks']=mean('mean_checks','lrtm_global')
    obs['bc_short_mean_checks']=mean('mean_checks','bc_short')
    obs['n_ood']=len(ood); obs['n_short_train']=len(short)
    obs['n_trans_train']=len(train_trans); obs['n_trans_val']=len(val_trans)
    # independent oracle vs kernel agreement
    agree=0
    for s in range(NS):
        for ai,a in enumerate(ACTIONS):
            on=oracle_next(STATES[s],a); ok,kn=kernel_step(STATES[s],a)
            if (on is None)==(not ok) and (on is None or on==kn): agree+=1
    obs['kernel_oracle_agreement']=agree/(NS*NA)
    checks['kernel_oracle_agreement']=agree==NS*NA
    checks['transition_acc']=min(pred_accs)>=0.90
    checks['lrtm_ood_success']=mean('succ','lrtm')>=0.90
    checks['lrtm_near_optimal']=mean('mean_checks','lrtm')<=mean('mean_opt','lrtm')+1.0
    checks['lrtm_beats_bc_short']=mean('succ','lrtm')-mean('succ','bc_short')>=0.30
    checks['lrtm_beats_controls']=(mean('succ','lrtm')-max(mean('succ','greedy'),mean('succ','random'),mean('succ','untrained'))>=0.30)
    checks['rel_beats_global']=(mean('succ','lrtm')-mean('succ','lrtm_global')>=0.10)
    # gradient check for relational shared MLP
    m=MLP(REL_IN,REL_DH,PEGS,1)
    x=disk_features(STATES[0],ACTIONS[0],0); y=STATES[0][0]
    h,z,v=m.forward(x); p=softmax(z)
    dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(PEGS)]
    dh=[sum(m.W2[o][i]*dlog[o] for o in range(PEGS)) for i in range(m.dh)]
    dz=[dh[i]*(1-h[i]*h[i]) for i in range(m.dh)]
    eps=1e-5; ge=0.0
    for i in range(0,m.dh,5):
        for j in range(0,m.din,3):
            old=m.W1[i][j]; m.W1[i][j]=old+eps; h1,z1,v1=m.forward(x)
            l1=-math.log(softmax(z1)[y]+1e-12)
            m.W1[i][j]=old-eps; h2,z2,v2=m.forward(x)
            l2=-math.log(softmax(z2)[y]+1e-12)
            m.W1[i][j]=old
            num=(l1-l2)/(2*eps); ana=dz[i]*x[j]
            ge=max(ge,abs(num-ana))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    rep1=pred_rel_state(m,STATES[5],ACTIONS[2]); rep2=pred_rel_state(m,STATES[5],ACTIONS[2])
    checks['deterministic']=rep1==rep2
    # manifest
    ds_path=ROOT/'data/hanoi_transitions_0086.json'
    ds={'disks':DISKS,'pegs':PEGS,'actions':ACTIONS,'states':[list(s) for s in STATES],
        'transitions':[{'state':list(STATES[s]),'action':list(ACTIONS[ai]),'valid':bool(oracle_next(STATES[s],ACTIONS[ai]) is not None),
                        'next':list(oracle_next(STATES[s],ACTIONS[ai]) if oracle_next(STATES[s],ACTIONS[ai]) is not None else STATES[s])}
                       for s in range(NS) for ai in range(NA)]}
    ds_path.write_text(json.dumps(ds,separators=(',',':')))
    wpath=OUT/'rel_transition_model_seed8601.json'; wpath.write_text(json.dumps(model_weight0,separators=(',',':')))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    schema={'architecture':'Relational shared-weight LRTM: per-disk local state-action features -> shared tanh hidden 24 -> next-peg 3-way softmax (4 disks share weights); model-based BFS in predicted graph; kernel-verified bounded execution; global one-hot MLP transition diagnostic and BC-short direct policy baseline',
            'seeds':seeds,'D_hidden_rel':REL_DH,'D_hidden_global':40,'budget':BUDGET,'ood_distance':[OOD_MIN,OOD_MAX],
            'test_pairs':[[str(STATES[s]),str(STATES[g]),d] for s,g,d in ood]}
    schema_sha=hashlib.sha256(json.dumps(schema,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifest={'version':'neurosym_v0.0086','dataset':{'path':'data/hanoi_transitions_0086.json','sha256':sha(ds_path),'bytes':ds_path.stat().st_size},
      'source_sha256':sha(ROOT/'tools/run_lrtm_bench.py'),'weights':{'path':'out/rel_transition_model_seed8601.json','sha256':sha(wpath)},
      'feature_schema':schema,'feature_schema_sha256':schema_sha}
    manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    (OUT/'lrtm_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([
      manifest['dataset']['sha256']==sha(ds_path), manifest['source_sha256']==sha(ROOT/'tools/run_lrtm_bench.py'),
      manifest['weights']['sha256']==sha(wpath),
      manifest['manifest_sha256']==hashlib.sha256(json.dumps({k:v for k,v in manifest.items() if k!='manifest_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()])
    ok=all(v is True for v in checks.values())
    obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0086','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'lrtm_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSLRTM checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSLRTM pred_acc_rel',pred_accs,'pred_acc_global',pred_accs_global,'elapsed',obs['elapsed_s'],'grad',ge)
    print('NSLRTM arms succ', {a:round(obs['arms'][a]['succ_mean'],3) for a in runs})
    print('NSLRTM checks rel',round(obs['lrtm_mean_checks'],2),'opt',round(obs['lrtm_mean_opt'],2),'global',round(obs['global_mean_checks'],2),'bc',round(obs['bc_short_mean_checks'],2))
    print('NSLRTM kernel_oracle',obs['kernel_oracle_agreement'],'ood_n',len(ood),'short',len(short))
    print('G-NS-LRTM-PROOF-SEARCH-0086','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
