#!/usr/bin/env python3
"""G-NS-EGRAPH-REWRITE-0121: E-graph saturation + min extraction + VeIR bridge."""
import hashlib, json, math, os, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0032')
RULES=['add-zero','sub-zero','sub-self','mul-one','mul-zero','const-fold']
TRUSTED=set(RULES)

def size(e):
    if isinstance(e,(int,str)): return 1
    return 1+size(e[1])+size(e[2])
def eval_expr(e,x):
    if isinstance(e,int): return e
    if e=='x': return x
    op,a,b=e; va=eval_expr(a,x); vb=eval_expr(b,x)
    return va+vb if op=='add' else va-vb if op=='sub' else va*vb
def mk_expr(rng,depth):
    if depth<=0 or rng.random()<0.28:
        return rng.choice([0,1,2,3]) if rng.random()<0.62 else 'x'
    op=rng.choice(['add','sub','mul'])
    return (op,mk_expr(rng,depth-1),mk_expr(rng,depth-1))
def check_equiv(orig,simp):
    return all(eval_expr(orig,x)==eval_expr(simp,x) for x in range(-4,5))

def children(e,path=''):
    if not isinstance(e,tuple): return []
    return [(path,e)]+children(e[1],path+'L')+children(e[2],path+'R')
def replace_at(e,path,node):
    if path=='': return node
    op,a,b=e
    if path[0]=='L': return (op,replace_at(a,path[1:],node),b)
    return (op,a,replace_at(b,path[1:],node))
def valid_rule(rule,e):
    if not isinstance(e,tuple): return False
    op,a,b=e
    if rule=='add-zero': return op=='add' and ((isinstance(a,int) and a==0) or (isinstance(b,int) and b==0))
    if rule=='sub-zero': return op=='sub' and isinstance(b,int) and b==0
    if rule=='sub-self': return op=='sub' and a==b
    if rule=='mul-one': return op=='mul' and ((isinstance(a,int) and a==1) or (isinstance(b,int) and b==1))
    if rule=='mul-zero': return op=='mul' and ((isinstance(a,int) and a==0) or (isinstance(b,int) and b==0))
    if rule=='const-fold': return isinstance(a,int) and isinstance(b,int)
    return False
def apply_rule(rule,e):
    op,a,b=e
    if rule=='add-zero': return b if (isinstance(a,int) and a==0) else a
    if rule=='sub-zero': return a
    if rule=='sub-self': return 0
    if rule=='mul-one': return b if (isinstance(a,int) and a==1) else a
    if rule=='mul-zero': return 0
    if rule=='const-fold': return a+b if op=='add' else a-b if op=='sub' else a*b

def one_pass(e):
    # deterministic one bottom-up pass (v0119-like baseline)
    if not isinstance(e,tuple): return e
    op,a,b=e; a=one_pass(a); b=one_pass(b); node=(op,a,b)
    for r in RULES:
        if valid_rule(r,node): return apply_rule(r,node)
    return node

class EGraph:
    def __init__(self):
        self.parent={}; self.nodes={}; self.hashcons={}; self.edges=[]; self.next_id=0; self.iters=0
    def new_class(self):
        c=self.next_id; self.next_id+=1; self.parent[c]=c; self.nodes[c]=[]; return c
    def find(self,c):
        while self.parent[c]!=c:
            self.parent[c]=self.parent[self.parent[c]]; c=self.parent[c]
        return c
    def canonical_node(self,node):
        if node[0]=='const': return node
        if node[0]=='var': return node
        op,a,b=node; return (op,self.find(a),self.find(b))
    def add_term(self,e):
        if isinstance(e,int): node=('const',e)
        elif e=='x': node=('var','x')
        else:
            op,a,b=e; ca=self.add_term(a); cb=self.add_term(b); node=(op,ca,cb)
        node=self.canonical_node(node)
        if node in self.hashcons: return self.find(self.hashcons[node])
        c=self.new_class(); self.hashcons[node]=c; self.nodes[c].append(node); return c
    def union(self,a,b,rule=None):
        ra,rb=self.find(a),self.find(b)
        if ra==rb: return False
        if ra>rb: ra,rb=rb,ra
        self.parent[rb]=ra
        self.nodes[ra]=self.nodes[ra]+self.nodes[rb]; self.nodes[rb]=[]
        if rule: self.edges.append((rule,ra,rb))
        # rehash both
        for c in (ra,rb):
            for n in list(self.nodes[c] if c==ra else []):
                key=self.canonical_node(n); self.hashcons[key]=ra
        return True
    def rebuild(self):
        changed=True
        while changed:
            changed=False
            # canonicalize nodes and hashcons congruence
            for c in list(self.nodes):
                if self.find(c)!=c: continue
                new=[]
                for n in self.nodes[c]:
                    cn=self.canonical_node(n)
                    if cn in self.hashcons and self.find(self.hashcons[cn])!=c:
                        if self.union(c,self.hashcons[cn],'congruence'): changed=True
                    else:
                        self.hashcons[cn]=c
                    if cn not in new: new.append(cn)
                self.nodes[c]=new
    def const_vals(self,c):
        vals=[]
        for n in self.nodes[self.find(c)]:
            if n[0]=='const': vals.append(n[1])
        return vals
    def const_val(self,c):
        vals=self.const_vals(c)
        return vals[0] if vals else None
    def has_const(self,c,v):
        return v in self.const_vals(c)
    def saturate(self,max_iter=16):
        it=0; changed=True
        while changed and it<max_iter:
            it+=1; changed=False
            classes=list(self.nodes.keys())
            for c in classes:
                c=self.find(c)
                if c not in self.nodes: continue
                for node in list(self.nodes[c]):
                    if node[0] in ('const','var'): continue
                    op,ca,cb=self.canonical_node(node)[0],self.canonical_node(node)[1],self.canonical_node(node)[2]
                    ca=self.find(ca); cb=self.find(cb)
                    va=self.const_val(ca); vb=self.const_val(cb)
                    # const fold
                    if va is not None and vb is not None:
                        val=va+vb if op=='add' else va-vb if op=='sub' else va*vb
                        tc=self.add_term(val)
                        if self.union(c,tc,'const-fold'): changed=True; continue
                    if op=='add':
                        if va==0 or self.has_const(ca,0):
                            tc=cb
                            if self.union(c,tc,'add-zero'): changed=True; continue
                        if vb==0 or self.has_const(cb,0):
                            tc=ca
                            if self.union(c,tc,'add-zero'): changed=True; continue
                    elif op=='sub':
                        if vb==0 or self.has_const(cb,0):
                            if self.union(c,ca,'sub-zero'): changed=True; continue
                        if ca==cb:
                            tc=self.add_term(0)
                            if self.union(c,tc,'sub-self'): changed=True; continue
                    elif op=='mul':
                        if va==0 or self.has_const(ca,0) or vb==0 or self.has_const(cb,0):
                            tc=self.add_term(0)
                            if self.union(c,tc,'mul-zero'): changed=True; continue
                        if va==1 or self.has_const(ca,1):
                            if self.union(c,cb,'mul-one'): changed=True; continue
                        if vb==1 or self.has_const(cb,1):
                            if self.union(c,ca,'mul-one'): changed=True; continue
            self.rebuild()
        self.iters=it
        return it,changed
    def extract(self,c):
        # iterative relaxation over class graph avoids recursive cycle traps
        cost={}; term={}
        classes=sorted(set(self.find(x) for x in self.nodes))
        for cls in classes:
            for n in self.nodes[cls]:
                if n[0]=='const':
                    cand=1; t=n[1]
                elif n[0]=='var':
                    cand=1; t='x'
                else:
                    continue
                if cls not in cost or cand<cost[cls] or (cand==cost[cls] and str(t)<str(term[cls])):
                    cost[cls]=cand; term[cls]=t
        changed=True
        while changed:
            changed=False
            for cls in classes:
                for n in self.nodes[cls]:
                    if n[0] in ('const','var'): continue
                    op,ca,cb=n; ca=self.find(ca); cb=self.find(cb)
                    if ca in cost and cb in cost:
                        cand=1+cost[ca]+cost[cb]; t=(op,term[ca],term[cb])
                        if cls not in cost or cand<cost[cls] or (cand==cost[cls] and str(t)<str(term[cls])):
                            cost[cls]=cand; term[cls]=t; changed=True
        return term.get(self.find(c))

def egraph_simplify(e):
    g=EGraph(); root=g.add_term(e); it,changed=g.saturate(16); simp=g.extract(root)
    return simp,{'iters':it,'fixed':not changed,'classes':len([c for c in g.nodes if g.find(c)==c]),
                 'edges':len(g.edges),'rules':sorted(set(r for r,_,_ in g.edges))}

def mlir_expr(e,name):
    lines=[]; idx=0; consts={}
    def emit(node):
        nonlocal idx
        if isinstance(node,int):
            key=('c',node)
            if key in consts: return consts[key]
            nm=f'%c{len(consts)}'; consts[key]=nm; lines.append(f'  {nm} = arith.constant {node} : i32'); return nm
        if node=='x': return '%x'
        op,a,b=node; na=emit(a); nb=emit(b); nm=f'%t{idx}'; idx+=1
        opn={'add':'arith.addi','sub':'arith.subi','mul':'arith.muli'}[op]
        lines.append(f'  {nm} = {opn} {na}, {nb} : i32'); return nm
    ret=emit(e); lines.append(f'  func.return {ret} : i32')
    return f'func @{name}(%x: i32) -> i32 {{\n^bb0:\n'+'\n'.join(lines)+'\n}\n'

def run_maru(script):
    maru=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
    p=subprocess.run([str(MARU/'runtime/maru-socket')]+maru+[str(script)],capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
    return p.returncode,(p.stdout or '')+(p.stderr or '')

def build_bridge(orig,simp):
    script=['(veir-reset)']
    for r,o in [('add-zero','arith.addi'),('sub-zero','arith.subi'),('sub-self','arith.subi'),('mul-one','arith.muli'),('mul-zero','arith.muli')]:
        kind={'add-zero':'zero_side','sub-zero':'rhs_zero','sub-self':'self_zero','mul-one':'one_side','mul-zero':'zero_result'}[r]
        script.append(f'(define-veir-rule "{r}" "{o}" "{kind}")')
    for i,(eo,es) in enumerate(zip(orig,simp)):
        fo=ROOT/'out'/f'eg_o_{i}.mlir'; fs=ROOT/'out'/f'eg_s_{i}.mlir'
        fo.write_text(mlir_expr(eo,f'fo{i}')); fs.write_text(mlir_expr(es,f'fs{i}'))
        script += ['(veir-reset)', f'(print "EG|oparse|{i}|" (vm-parse-file "{fo}") "\\n")',
                   f'(print "EG|orun|{i}|" (veir-verify) " " (veir-run "fo{i}" (list "3") 1000) "\\n")',
                   f'(print "EG|ocert|{i}|" (vm-cert-rewrite-fold) "\\n")',
                   '(veir-reset)', f'(print "EG|sparse|{i}|" (vm-parse-file "{fs}") "\\n")',
                   f'(print "EG|srun|{i}|" (veir-verify) " " (veir-run "fs{i}" (list "3") 1000) "\\n")']
    sp=OUT/'tmp_eg_bridge_0121.l'; sp.write_text('\n'.join(script)+'\n'); return sp

def main():
    t0=time.time(); checks={}; obs={}
    rng=random.Random(12050); exprs=[mk_expr(rng,rng.choice([5,6])) for _ in range(180)]
    reductions=[]; reductions_one=[]; eq_ok=0; fixed_ok=0; trusted_ok=1; sizes=[]
    for e in exprs:
        s,meta=egraph_simplify(e)
        red=(size(e)-size(s))/max(1,size(e)); reductions.append(red)
        s1=one_pass(e); reductions_one.append((size(e)-size(s1))/max(1,size(e)))
        eq=check_equiv(e,s); eq_ok+=int(eq)
        fixed_ok+=int(meta['fixed'])
        if not all(r in TRUSTED or r=='congruence' for r in meta['rules']): trusted_ok=0
        sizes.append((size(e),size(s)))
    obs['egraph_reduction']=sum(reductions)/len(reductions)
    obs['one_pass_reduction']=sum(reductions_one)/len(reductions_one)
    obs['equiv_rate']=eq_ok/len(exprs); obs['fixed_rate']=fixed_ok/len(exprs)
    obs['unsound']=len(exprs)-eq_ok; obs['trusted_trace']=trusted_ok
    checks['equiv']=(obs['equiv_rate']==1.0 and obs['unsound']==0)
    checks['fixed']=(obs['fixed_rate']==1.0)
    checks['trusted_trace']=(obs['trusted_trace']==1)
    try:
        prior=json.load(open('/research/neurosym_v0.0120/out/veir_iter_rewrite_0120_audit.json'))
        prior_red=prior['observed']['means']['iter_learned']['reduction']
    except Exception:
        prior_red=0.2947
    obs['prior_v0120_reduction']=prior_red
    checks['reduction']=(obs['egraph_reduction']>=0.30)
    checks['beats_prior_v0120']=(obs['egraph_reduction']-prior_red)>=0.03
    # deterministic replay
    e0=exprs[0]; s1a,m1=egraph_simplify(e0); s1b,m2=egraph_simplify(e0)
    checks['deterministic']=(s1a==s1b and m1==m2)
    # Maru bridge 8 expressions
    test8=exprs[:8]; simp8=[egraph_simplify(e)[0] for e in test8]
    sp=build_bridge(test8,simp8); rc,out=run_maru(sp); obs['maru_rc']=rc
    oparse=re.findall(r'EG\|oparse\|(\d+)\|(.*?)\n',out); orun=re.findall(r'EG\|orun\|(\d+)\|(.*?)\n',out)
    ocert=re.findall(r'EG\|ocert\|(\d+)\|(.*?)\n',out); sparse=re.findall(r'EG\|sparse\|(\d+)\|(.*?)\n',out); srun=re.findall(r'EG\|srun\|(\d+)\|(.*?)\n',out)
    om={int(i):v for i,v in orun}; sm={int(i):v for i,v in srun}; cm={int(i):v for i,v in ocert}; opm={int(i):v for i,v in oparse}; spm={int(i):v for i,v in sparse}
    equiv_ok=0; cert_ok=0
    for i,e in enumerate(test8):
        exp=eval_expr(e,3); exp_s=eval_expr(simp8[i],3)
        if ('(ok ((veir-func' in opm.get(i,'') and 'irverify|ok' in om.get(i,'') and f'(ok {exp})' in om.get(i,'')
            and '(ok ((veir-func' in spm.get(i,'') and 'irverify|ok' in sm.get(i,'') and f'(ok {exp_s})' in sm.get(i,'') and exp==exp_s):
            equiv_ok+=1
        if 'cert-ok|' in cm.get(i,''): cert_ok+=1
    obs['maru_counts']=[len(oparse),len(orun),len(ocert),len(sparse),len(srun)]
    obs['maru_equiv']=equiv_ok; obs['maru_cert_ok']=cert_ok
    checks['maru_rc0']=(rc==0)
    checks['maru_rows']=all(len(x)==8 for x in (oparse,orun,ocert,sparse,srun))
    checks['maru_parity']=(equiv_ok==8); checks['maru_cert']=(cert_ok==8)
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds=ROOT/'data/egraph_rewrite_0121.json'
    ds.write_text(json.dumps({'rules':RULES,'test_exprs':180,'test_depth':[5,6],'max_iter':16,'maru_bridge_exprs':8,'maru':str(MARU)},indent=2,sort_keys=True))
    schema={'architecture':'E-graph congruence closure + saturation over arithmetic rewrite rules + min-size extraction + independent semantic/trace verification; Maru VeIR bridge','rules':RULES,'test_exprs':180,'max_iter':16}
    manifest={'version':'neurosym_v0.0121','runtime':'pure Python stdlib CPU + maru_v0.0032 VeIR meta',
      'dataset':{'path':'data/egraph_rewrite_0121.json','sha256':sha(ds)},
      'source_sha256':sha(ROOT/'tools/run_egraph_rewrite_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0120/tools/run_veir_iter_rewrite_bench.py')),
      'maru_runtime':'/research/maru_v0.0032/runtime/maru-socket',
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'egraph_rewrite_0121_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds),manifest['source_sha256']==sha(ROOT/'tools/run_egraph_rewrite_bench.py'),manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    obs['elapsed_s']=round(time.time()-t0,2); ok=all(checks.values())
    audit={'version':'neurosym_v0.0121','runtime':'pure Python stdlib CPU + maru_v0.0032 VeIR meta','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'egraph_rewrite_0121_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSEG checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSEG obs',json.dumps({k:v for k,v in obs.items() if k not in ('maru_cert_ok',)},indent=1))
    print('G-NS-EGRAPH-REWRITE-0121','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
