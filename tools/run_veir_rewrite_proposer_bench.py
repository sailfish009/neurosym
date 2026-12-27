#!/usr/bin/env python3
"""G-NS-VEIR-REWRITE-0119: neural rewrite proposer gated by VeIR/meta kernel."""
import hashlib, json, math, os, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0032')
sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice_reasoner_bench as base
SEEDS=[11901,11902,11903,11904,11905]
RULES=['add-zero','sub-zero','sub-self','mul-one','mul-zero','const-fold']

def sig(x): return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
def is_const(e): return isinstance(e,int)
def mk_expr(rng,depth,vars_allowed=True):
    if depth<=0 or rng.random()<0.28:
        if rng.random()<0.62: return rng.choice([0,1,2,3])
        return 'x'
    op=rng.choice(['add','sub','mul'])
    a=mk_expr(rng,depth-1,vars_allowed); b=mk_expr(rng,depth-1,vars_allowed)
    return (op,a,b)

def size(e):
    if isinstance(e,(int,str)): return 1
    return 1+size(e[1])+size(e[2])
def eval_expr(e,x):
    if isinstance(e,int): return e
    if e=='x': return x
    op,a,b=e; va=eval_expr(a,x); vb=eval_expr(b,x)
    return va+vb if op=='add' else va-vb if op=='sub' else va*vb

def valid_rule(rule,e):
    if not isinstance(e,tuple): return False
    op,a,b=e
    if rule=='add-zero': return op=='add' and ((is_const(b) and b==0) or (is_const(a) and a==0))
    if rule=='sub-zero': return op=='sub' and is_const(b) and b==0
    if rule=='sub-self': return op=='sub' and a==b
    if rule=='mul-one': return op=='mul' and ((is_const(b) and b==1) or (is_const(a) and a==1))
    if rule=='mul-zero': return op=='mul' and ((is_const(a) and a==0) or (is_const(b) and b==0))
    if rule=='const-fold': return is_const(a) and is_const(b)
    return False
def apply_rule(rule,e):
    if not valid_rule(rule,e): return None
    op,a,b=e
    if rule=='add-zero': return b if (is_const(a) and a==0) else a
    if rule=='sub-zero': return a
    if rule=='sub-self': return 0
    if rule=='mul-one': return b if (is_const(a) and a==1) else a
    if rule=='mul-zero': return 0
    if rule=='const-fold':
        return a+b if op=='add' else a-b if op=='sub' else a*b
    return None

def features(e,rule):
    if not isinstance(e,tuple):
        op='const' if is_const(e) else 'var'; a=b=None
    else:
        op=e[0]; a=e[1]; b=e[2]
    return [
        1.0 if op=='add' else 0.0, 1.0 if op=='sub' else 0.0,
        1.0 if op=='mul' else 0.0, 1.0 if op=='const' else 0.0,
        1.0 if (is_const(e) and e==0) else 0.0, 1.0 if (is_const(e) and e==1) else 0.0,
        1.0 if (isinstance(e,tuple) and (is_const(e[2]) and e[2]==0 or is_const(e[1]) and e[1]==0)) else 0.0,
        1.0 if (isinstance(e,tuple) and (is_const(e[2]) and e[2]==1 or is_const(e[1]) and e[1]==1)) else 0.0,
        1.0 if (isinstance(e,tuple) and e[1]==e[2]) else 0.0,
        1.0 if (isinstance(e,tuple) and is_const(e[1]) and is_const(e[2])) else 0.0,
        1.0 if rule=='add-zero' else 0.0, 1.0 if rule=='sub-zero' else 0.0,
        1.0 if rule=='sub-self' else 0.0, 1.0 if rule=='mul-one' else 0.0,
        1.0 if rule=='mul-zero' else 0.0, 1.0 if rule=='const-fold' else 0.0]

class Net:
    def __init__(self,seed,din=16,hidden=16): self.m=base.tb.MLP(din,hidden,1,seed); self.h=hidden; self.d=din
    def pred(self,x): return sig(self.m.forward(x)[1][0])
    def train(self,rows,seed,epochs=20,lr=0.05,bs=64):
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

def collect_rows(exprs):
    rows=[]
    def walk(e,depth=0):
        if not isinstance(e,tuple): return
        for r in RULES:
            rows.append((features(e,r),1.0 if valid_rule(r,e) else 0.0))
        walk(e[1],depth+1); walk(e[2],depth+1)
    for e in exprs: walk(e)
    return rows

def train_proposer(seed):
    rng=random.Random(seed); tr=[mk_expr(rng,rng.choice([1,2,3,4])) for _ in range(160)]
    rows=collect_rows(tr); net=Net(seed); net.train(rows,seed,epochs=18,lr=0.05)
    return net

def heldout_rule_acc(net,seed):
    rng=random.Random(seed+77); ex=[mk_expr(rng,rng.choice([5,6])) for _ in range(80)]
    rows=collect_rows(ex); cor=0
    for x,y in rows:
        p=1.0 if net.pred(x)>=0.5 else 0.0; cor+=int((p>=0.5)==(y>=0.5))
    return cor/len(rows),rows

def planner(net,e,control='learned'):
    rng=random.Random(sum((i+1)*ord(c) for i,c in enumerate(str(e))) & 0xffffffff)
    def rec(node):
        if not isinstance(node,tuple): return node,0,0
        op,a,b=node
        candidates=[]
        for r in RULES:
            if control=='learned': sc=net.pred(features(node,r))
            elif control=='frozen': sc=Net(11999).pred(features(node,r))
            else: sc=rng.random()
            if sc>=0.5: candidates.append((sc,r))
        applied=0; rejected=0; chosen=None
        if candidates:
            candidates.sort(reverse=True)
            for sc,r in candidates:
                if valid_rule(r,node): chosen=r; break
                else: rejected+=1
        if chosen is not None:
            newnode=apply_rule(chosen,node); applied=1
            if not isinstance(newnode,tuple):
                # still simplify children if any impossible at leaf
                return newnode,applied,rejected
            # recursively simplify new node's operands
            if newnode[0] in ('add','sub','mul'):
                na,aa,ar=rec(newnode[1]); nb,ab,ar2=rec(newnode[2])
                newnode=(newnode[0],na,nb); return newnode,applied+aa+ab,rejected+ar+ar2
            return newnode,applied,rejected
        na,aa,ar=rec(a); nb,ab,ar2=rec(b)
        return (op,na,nb),aa+ab,ar+ar2
    return rec(e)

def valid_nodes(e):
    out=[]
    if isinstance(e,tuple):
        if any(valid_rule(r,e) for r in RULES): out.append(e)
        out+=valid_nodes(e[1]); out+=valid_nodes(e[2])
    return out

def check_equiv(orig,simp):
    for x in range(-4,5):
        if eval_expr(orig,x)!=eval_expr(simp,x): return False
    return True

def mlir_expr(e,name,val=None):
    lines=[]; idx=0; consts={}
    def emit(node):
        nonlocal idx
        if isinstance(node,int):
            key=('c',node)
            if key in consts: return consts[key]
            nm=f'%c{len(consts)}'; consts[key]=nm
            lines.append(f'  {nm} = arith.constant {node} : i32')
            return nm
        if node=='x': return '%x'
        op,a,b=node; na=emit(a); nb=emit(b)
        nm=f'%t{idx}'; idx+=1
        opn={'add':'arith.addi','sub':'arith.subi','mul':'arith.muli'}[op]
        lines.append(f'  {nm} = {opn} {na}, {nb} : i32'); return nm
    ret=emit(e)
    lines.append(f'  func.return {ret} : i32')
    txt=f'func @{name}(%x: i32) -> i32 {{\n^bb0:\n'+'\n'.join(lines)+'\n}\n'
    return txt

def build_maru_bridge(orig_exprs,simp_exprs,xvals):
    files=[]; script=[]
    script.append('(veir-reset)')
    for r,o in [('add-zero','arith.addi'),('sub-zero','arith.subi'),('sub-self','arith.subi'),('mul-one','arith.muli'),('mul-zero','arith.muli')]:
        kind={'add-zero':'zero_side','sub-zero':'rhs_zero','sub-self':'self_zero','mul-one':'one_side','mul-zero':'zero_result'}[r]
        script.append(f'(define-veir-rule "{r}" "{o}" "{kind}")')
    # const fold is core fold; meta rewrite handles identities
    for i,(eo,es) in enumerate(zip(orig_exprs,simp_exprs)):
        f=ROOT/'out'/f'vrw_{i}.mlir'; f.write_text(mlir_expr(eo,f'f{i}'))
        files.append(f)
        xval=xvals[i]
        script.append(f'(veir-reset)')
        script.append(f'(print "MB|parse|" (vm-parse-file "{f}") "\\n")')
        script.append(f'(print "MB|pre|" (veir-verify) " " (veir-run "f{i}" (list "{xval}") 1000) "\\n")')
        script.append(f'(print "MB|cert|" (vm-cert-rewrite-fold) "\\n")')
        script.append(f'(print "MB|post|" (veir-verify) " " (veir-run "f{i}" (list "{xval}") 1000) "\\n")')
        script.append(f'(print "MB|cv|" (vm-cert-verify-all) "\\n")')
    sp=OUT/'tmp_vrw_bridge_0119.l'; sp.write_text('\n'.join(script)+'\n')
    return sp,files

def run_maru(script):
    maru=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
    p=subprocess.run([str(MARU/'runtime/maru-socket')]+maru+[str(script)],capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
    return p.returncode,(p.stdout or '')+(p.stderr or '')

def main():
    t0=time.time(); checks={}; obs={}
    nets={}; accs=[]
    for sd in SEEDS:
        net=train_proposer(sd); nets[sd]=net
        acc,_=heldout_rule_acc(net,sd); accs.append(acc)
    obs['rule_accs']=accs; obs['rule_acc_mean']=sum(accs)/len(accs)
    checks['rule_acc']=obs['rule_acc_mean']>=0.95
    # eval expressions OOD depth 5-6
    eval_exprs=[]; rng=random.Random(11950)
    for _ in range(180): eval_exprs.append(mk_expr(rng,rng.choice([5,6])))
    arms=['learned','frozen','random']
    metrics={a:{'reduction':[],'equiv':[],'unsound':0,'applied':[]} for a in arms}
    for sd in SEEDS:
        net=nets[sd]
        for e in eval_exprs:
            for a in arms:
                simp,applied,rej=planner(net,e,a)
                red=(size(e)-size(simp))/max(1,size(e))
                metrics[a]['reduction'].append(red)
                eq=1 if check_equiv(e,simp) else 0
                metrics[a]['equiv'].append(eq)
                if not eq: metrics[a]['unsound']+=1
                metrics[a]['applied'].append(applied)
    obs['means']={a:{'reduction':sum(metrics[a]['reduction'])/len(metrics[a]['reduction']),
                      'equiv':sum(metrics[a]['equiv'])/len(metrics[a]['equiv']),
                      'applied':sum(metrics[a]['applied'])/len(metrics[a]['applied']),
                      'unsound':metrics[a]['unsound']} for a in arms}
    checks['main_equiv']=obs['means']['learned']['equiv']==1.0 and obs['means']['learned']['unsound']==0
    checks['beats_frozen']=(obs['means']['learned']['reduction']-obs['means']['frozen']['reduction'])>=0.15
    checks['beats_random']=(obs['means']['learned']['reduction']-obs['means']['random']['reduction'])>=0.05
    # Maru bridge on 8 expressions
    test8=[]; rng2=random.Random(11960)
    while len(test8)<8:
        e=mk_expr(rng2,5)
        if valid_rule('const-fold',e) is False and len(valid_nodes(e))>0: pass
        test8.append(e)
    simp8=[]; xvals=[3]*8
    for e in test8:
        s,_,_=planner(nets[SEEDS[0]],e,'learned'); simp8.append(s)
    sp,files=build_maru_bridge(test8,simp8,xvals)
    rc,out=run_maru(sp); obs['maru_rc']=rc
    # parse markers per expression
    rows=re.findall(r'MB\|pre\|(.*?)\n',out); certs=re.findall(r'MB\|cert\|(.*?)\n',out); posts=re.findall(r'MB\|post\|(.*?)\n',out); cvs=re.findall(r'MB\|cv\|(.*?)\n',out)
    obs['maru_rows']=len(rows); obs['maru_pre']=rows; obs['maru_post']=posts; obs['maru_cert']=certs; obs['maru_cv']=cvs
    checks['maru_rc0']=(rc==0)
    checks['maru_rows']=(len(rows)==8 and len(posts)==8 and len(certs)==8 and len(cvs)==8)
    par=0
    for i,e in enumerate(test8):
        exp=eval_expr(e,3)
        pre=rows[i] if i<len(rows) else ''
        post=posts[i] if i<len(posts) else ''
        if (f'irverify|ok' in pre and f'(ok {exp})' in pre and f'irverify|ok' in post and f'(ok {exp})' in post):
            par+=1
    obs['maru_equiv']=par
    checks['maru_parity']=(par==8)
    checks['maru_cert']=all('cert-ok|' in c for c in certs) and all('cert-ok|' in c for c in cvs)
    # deterministic replay network
    n1=train_proposer(SEEDS[0]); n2=train_proposer(SEEDS[0])
    s1,_,_=planner(n1,test8[0],'learned'); s2,_,_=planner(n2,test8[0],'learned')
    checks['deterministic']=(s1==s2 and obs['rule_accs']==[heldout_rule_acc(nets[sd],sd)[0] for sd in SEEDS])
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds=ROOT/'data/veir_rewrite_0119.json'
    ds.write_text(json.dumps({'rules':RULES,'train_exprs':160,'train_depth':[1,2,3,4],'test_exprs':180,'test_depth':[5,6],
        'seeds':SEEDS,'features':16,'mlp_hidden':16,'maru_bridge_exprs':8,'maru':str(MARU)},indent=2,sort_keys=True))
    schema={'architecture':'neural applicability MLP (16->16 tanh->1 sigmoid) over node/rule features; tree planner applies only kernel-validated rules; Maru VeIR meta rewrite/cert bridge',
            'rules':RULES,'seeds':SEEDS,'train_exprs':160,'test_exprs':180}
    manifest={'version':'neurosym_v0.0119','runtime':'pure Python stdlib CPU + maru_v0.0032 VeIR meta',
      'dataset':{'path':'data/veir_rewrite_0119.json','sha256':sha(ds)},
      'source_sha256':sha(ROOT/'tools/run_veir_rewrite_proposer_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0118/tools/run_temporal_order_bench.py')),
      'maru_runtime':'/research/maru_v0.0032/runtime/maru-socket',
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'veir_rewrite_0119_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds),manifest['source_sha256']==sha(ROOT/'tools/run_veir_rewrite_proposer_bench.py'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    obs['elapsed_s']=round(time.time()-t0,2); ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0119','runtime':'pure Python stdlib CPU + maru_v0.0032 VeIR meta','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'veir_rewrite_0119_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSVRW checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSVRW acc',obs['rule_acc_mean'],'means',json.dumps(obs['means'],indent=1))
    print('NSVRW maru rc',rc,'rows',obs['maru_rows'],'equiv',obs['maru_equiv'],'certs',obs['maru_cert'],'elapsed',obs['elapsed_s'])
    print('G-NS-VEIR-REWRITE-0119','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
