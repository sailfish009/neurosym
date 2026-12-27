#!/usr/bin/env python3
"""G-NS-VEIR-REWRITE-ITER-0120: neural rewrite proposer gated by VeIR/meta kernel."""
import hashlib, json, math, os, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0032')
sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_lattice_reasoner_bench as base
SEEDS=[12001,12002,12003,12004,12005]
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

def children_with_path(e,path=''):
    out=[]
    if not isinstance(e,tuple): return out
    out.append((path,e))
    out+=children_with_path(e[1],path+'L')
    out+=children_with_path(e[2],path+'R')
    return out

def replace_at(e,path,node):
    if path=='' : return node
    op,a,b=e
    if path[0]=='L': return (op,replace_at(a,path[1:],node),b)
    return (op,a,replace_at(b,path[1:],node))

def iter_planner(net,e,control='iter_learned',max_steps=20,seed=0):
    rng=random.Random(seed)
    cur=e; applied=0; rejected=0
    for step in range(max_steps):
        cands=[]
        for path,node in children_with_path(cur):
            if path=='' : continue
            for r in RULES:
                if control=='iter_learned': sc=net.pred(features(node,r))
                elif control=='iter_frozen': sc=Net(12099).pred(features(node,r))
                elif control=='iter_random': sc=rng.random()
                elif control=='greedy_learned': sc=net.pred(features(node,r))
                else: sc=rng.random()
                if sc>=0.5:
                    if valid_rule(r,node): cands.append((sc,path,node,r))
                    else: rejected+=1
        if not cands: break
        cands.sort(reverse=True)
        sc,path,node,r=cands[0]
        cur=replace_at(cur,path,apply_rule(r,node)); applied+=1
        if control=='greedy_learned':
            # v0119-like one-shot per node: still iterative but only one rule per path? approximate baseline via existing greedy planner below
            break
    return cur,applied,rejected

def build_maru_bridge(orig_exprs,simp_exprs,xval=3):
    script=['(veir-reset)']
    for r,o in [('add-zero','arith.addi'),('sub-zero','arith.subi'),('sub-self','arith.subi'),('mul-one','arith.muli'),('mul-zero','arith.muli')]:
        kind={'add-zero':'zero_side','sub-zero':'rhs_zero','sub-self':'self_zero','mul-one':'one_side','mul-zero':'zero_result'}[r]
        script.append(f'(define-veir-rule "{r}" "{o}" "{kind}")')
    for i,(eo,es) in enumerate(zip(orig_exprs,simp_exprs)):
        fo=ROOT/'out'/f'vio_{i}.mlir'; fs=ROOT/'out'/f'vis_{i}.mlir'
        fo.write_text(mlir_expr(eo,f'fo{i}')); fs.write_text(mlir_expr(es,f'fs{i}'))
        script.append('(veir-reset)')
        script.append(f'(print "MB|oparse|{i}|" (vm-parse-file "{fo}") "\\n")')
        script.append(f'(print "MB|orun|{i}|" (veir-verify) " " (veir-run "fo{i}" (list "{xval}") 1000) "\\n")')
        script.append(f'(print "MB|ocert|{i}|" (vm-cert-rewrite-fold) "\\n")')
        script.append('(veir-reset)')
        script.append(f'(print "MB|sparse|{i}|" (vm-parse-file "{fs}") "\\n")')
        script.append(f'(print "MB|srun|{i}|" (veir-verify) " " (veir-run "fs{i}" (list "{xval}") 1000) "\\n")')
    sp=OUT/'tmp_vio_bridge_0120.l'; sp.write_text('\n'.join(script)+'\n')
    return sp

def main():
    t0=time.time(); checks={}; obs={}
    nets={}; accs=[]
    for sd in SEEDS:
        net=train_proposer(sd); nets[sd]=net; acc,_=heldout_rule_acc(net,sd); accs.append(acc)
    obs['rule_accs']=accs; obs['rule_acc_mean']=sum(accs)/len(accs)
    checks['rule_acc']=obs['rule_acc_mean']>=0.95
    rng=random.Random(12050); eval_exprs=[mk_expr(rng,rng.choice([5,6])) for _ in range(180)]
    arms=['iter_learned','iter_frozen','iter_random','greedy_learned']
    metrics={a:{'reduction':[],'equiv':[],'unsound':0,'applied':[]} for a in arms}
    for sd in SEEDS:
        net=nets[sd]
        for idx,e in enumerate(eval_exprs):
            # greedy baseline from v0119 planner
            for a in arms:
                if a=='greedy_learned':
                    simp,applied,rej=planner(net,e,'learned')
                else:
                    simp,applied,rej=iter_planner(net,e,a,max_steps=20,seed=sd*1000+idx)
                red=(size(e)-size(simp))/max(1,size(e))
                eq=1 if check_equiv(e,simp) else 0
                metrics[a]['reduction'].append(red); metrics[a]['equiv'].append(eq)
                metrics[a]['applied'].append(applied)
                if not eq: metrics[a]['unsound']+=1
    obs['means']={a:{'reduction':sum(metrics[a]['reduction'])/len(metrics[a]['reduction']),
                      'equiv':sum(metrics[a]['equiv'])/len(metrics[a]['equiv']),
                      'applied':sum(metrics[a]['applied'])/len(metrics[a]['applied']),
                      'unsound':metrics[a]['unsound']} for a in arms}
    L=obs['means']['iter_learned']; F=obs['means']['iter_frozen']; R=obs['means']['iter_random']; G=obs['means']['greedy_learned']
    checks['main_equiv']=L['equiv']==1.0 and L['unsound']==0
    checks['beats_random']=(L['reduction']-R['reduction'])>=0.08
    checks['beats_greedy']=(L['reduction']-G['reduction'])>=0.05
    checks['beats_frozen']=(L['reduction']-F['reduction'])>=0.15
    # Maru bridge on 8 expressions
    rng2=random.Random(12060); test8=[]
    while len(test8)<8:
        e=mk_expr(rng2,5); test8.append(e)
    simp8=[]; xval=3
    for e in test8:
        s,_,_=iter_planner(nets[SEEDS[0]],e,'iter_learned',max_steps=20,seed=12060); simp8.append(s)
    sp=build_maru_bridge(test8,simp8,xval)
    rc,out=run_maru(sp); obs['maru_rc']=rc
    oparse=re.findall(r'MB\|oparse\|(\d+)\|(.*?)\n',out)
    orun=re.findall(r'MB\|orun\|(\d+)\|(.*?)\n',out)
    ocert=re.findall(r'MB\|ocert\|(\d+)\|(.*?)\n',out)
    sparse=re.findall(r'MB\|sparse\|(\d+)\|(.*?)\n',out)
    srun=re.findall(r'MB\|srun\|(\d+)\|(.*?)\n',out)
    obs['maru_counts']=[len(oparse),len(orun),len(ocert),len(sparse),len(srun)]
    checks['maru_rc0']=(rc==0)
    checks['maru_rows']=(all(len(x)==8 for x in (oparse,orun,ocert,sparse,srun)))
    equiv_ok=0; cert_ok=0
    om={int(i):v for i,v in orun}; sm={int(i):v for i,v in srun}
    cm={int(i):v for i,v in ocert}; opm={int(i):v for i,v in oparse}; spm={int(i):v for i,v in sparse}
    for i,e in enumerate(test8):
        exp=eval_expr(e,xval); exp_s=eval_expr(simp8[i],xval)
        ok=True
        if not (f'(ok ((veir-func' in opm.get(i,'') and f'irverify|ok' in om.get(i,'') and f'(ok {exp})' in om.get(i,'')): ok=False
        if not (f'(ok ((veir-func' in spm.get(i,'') and f'irverify|ok' in sm.get(i,'') and f'(ok {exp_s})' in sm.get(i,'')): ok=False
        if exp!=exp_s: ok=False
        if ok: equiv_ok+=1
        if 'cert-ok|' in cm.get(i,''): cert_ok+=1
    obs['maru_equiv']=equiv_ok; obs['maru_cert_ok']=cert_ok
    checks['maru_parity']=(equiv_ok==8)
    checks['maru_cert']=(cert_ok==8)
    # deterministic replay
    n1=train_proposer(SEEDS[0]); n2=train_proposer(SEEDS[0])
    s1,_,_=iter_planner(n1,test8[0],'iter_learned',20,12060)
    s2,_,_=iter_planner(n2,test8[0],'iter_learned',20,12060)
    checks['deterministic']=(s1==s2 and obs['rule_accs']==[heldout_rule_acc(nets[sd],sd)[0] for sd in SEEDS])
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds=ROOT/'data/veir_iter_rewrite_0120.json'
    ds.write_text(json.dumps({'rules':RULES,'train_exprs':160,'train_depth':[1,2,3,4],'test_exprs':180,'test_depth':[5,6],
        'seeds':SEEDS,'features':16,'mlp_hidden':16,'max_steps':20,'maru_bridge_exprs':8,'maru':str(MARU)},indent=2,sort_keys=True))
    schema={'architecture':'iterative neural rule proposer + kernel-validated rewrite loop; arms iter_learned/iter_frozen/iter_random/greedy_learned; Maru VeIR orig/simp run + cert bridge',
            'rules':RULES,'seeds':SEEDS,'train_exprs':160,'test_exprs':180,'max_steps':20}
    manifest={'version':'neurosym_v0.0120','runtime':'pure Python stdlib CPU + maru_v0.0032 VeIR meta',
      'dataset':{'path':'data/veir_iter_rewrite_0120.json','sha256':sha(ds)},
      'source_sha256':sha(ROOT/'tools/run_veir_iter_rewrite_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0119/tools/run_veir_rewrite_proposer_bench.py')),
      'maru_runtime':'/research/maru_v0.0032/runtime/maru-socket',
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'veir_iter_rewrite_0120_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds),manifest['source_sha256']==sha(ROOT/'tools/run_veir_iter_rewrite_bench.py'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    obs['elapsed_s']=round(time.time()-t0,2); ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0120','runtime':'pure Python stdlib CPU + maru_v0.0032 VeIR meta','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'veir_iter_rewrite_0120_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSIT checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSIT acc',obs['rule_acc_mean'],'means',json.dumps(obs['means'],indent=1))
    print('NSIT maru rc',rc,'counts',obs['maru_counts'],'equiv',obs['maru_equiv'],'cert',obs['maru_cert_ok'],'elapsed',obs['elapsed_s'])
    print('G-NS-VEIR-REWRITE-ITER-0120','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
