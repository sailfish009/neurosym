#!/usr/bin/env python3
"""G-NS-DLM-PROOF-0099: DLM proof.l pf-check/pf-prove-one over neurosym Horn plans."""
import hashlib, json, math, random, re, subprocess, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029'); DLM=Path('/research/dlm_v0.0818')
sys.path.insert(0,str(ROOT/'tools'))
import run_horn_cond_bench as hc
import run_lrtm_q16_bench as lq

Q=65536
def q16(v): return int(round(v*Q))
def make_lut(): return [q16(math.tanh(-4.0+i/128.0)) for i in range(1025)]
def forward_q16(x,W1,b1,W2,b2,lut):
    xq=[v*Q for v in x]; raw=[]
    for i in range(len(W1)):
        s=0
        for j in range(len(xq)): s+=lq.bq_mul(W1[i][j],xq[j])
        raw.append(s+b1[i])
    h=[]
    for a in raw:
        v=max(-4*Q,min(4*Q,a)); idx=((v+4*Q)*128)//Q
        h.append(lut[idx])
    z=[]
    for o in range(len(W2)):
        s=b2[o]
        for i in range(len(h)): s+=lq.bq_mul(W2[o][i],h[i])
        z.append(s)
    return z

def fmt_list(xs): return '(list '+' '.join(str(x) for x in xs)+')'
def fmt_atom_list(xs): return '(list '+' '.join(str(x) for x in xs)+')'

def main():
    t0=time.time(); checks={}; obs={}
    DESC=(1,0,1); N=6; NR=6
    rng=random.Random(9700); raw_rules=[hc.gen_rule(rng,N) for _ in range(NR)]
    rules=[(r,DESC) for r in raw_rules]
    # tasks same as v0097/v0098
    tasks=[]
    for start in range(1<<N):
        for goal in range(N):
            if (start>>goal)&1: continue
            dist={start:0}; par={start:None}; q=deque([start]); found=None
            while q:
                u=q.popleft(); d=dist[u]
                if (u>>goal)&1: found=u; break
                if d>=5: continue
                for ri,(rule,desc) in enumerate(rules):
                    v=hc.oracle_next(u,rule,desc)
                    if v!=u and v not in dist:
                        dist[v]=d+1; par[v]=(u,ri); q.append(v)
            if found is not None and 3<=dist[found]<=5:
                path=[]; cur=found
                while par[cur] is not None:
                    pv,ri=par[cur]; path.append(ri); cur=pv
                path.reverse(); tasks.append((start,goal,path))
    tasks.sort(key=lambda t:(len(t[2]),t[0],t[1]))
    obs['n_tasks']=len(tasks); obs['oracle_mean']=sum(len(t[2]) for t in tasks)/len(tasks)
    # Python Q16 reference graph + kernel-gated plans (same as v0097/v0098)
    W=json.loads((ROOT/'data/gated_seed9601.json').read_text())
    W1f=W['W1']; b1f=W['b1']; W2f=W['W2']; b2f=W['b2']
    W1=[[q16(v) for v in row] for row in W1f]; b1=[q16(v) for v in b1f]
    W2=[[q16(v) for v in row] for row in W2f]; b2=[q16(v) for v in b2f]; lut=make_lut()
    def pred_q(st,ri):
        ns=0
        for j in range(N):
            x=[int(v) for v in hc.feat(st,raw_rules[ri],DESC,j,'gated')]
            z=forward_q16(x,W1,b1,W2,b2,lut)
            if max(range(2),key=lambda k:z[k])==1: ns|=1<<j
        return ns
    mg={st:{ri:pred_q(st,ri) for ri in range(NR)} for st in range(64)}
    def py_plan(start,goal,budget=10):
        cur=start; attempts=[]; ck=0; bad=set()
        def bfs(u0):
            if (u0>>goal)&1: return []
            par={u0:(None,None)}; q=deque([u0])
            while q:
                u=q.popleft()
                if (u>>goal)&1: break
                for ri in range(NR):
                    if (u,ri) in bad: continue
                    v=mg[u][ri]
                    if v==u: continue
                    if v not in par: par[v]=(u,ri); q.append(v)
            target=None
            for u in par:
                if (u>>goal)&1: target=u; break
            if target is None: return None
            path=[]; v=target
            while v!=u0:
                pv,ri=par[v]; path.append(ri); v=pv
            return list(reversed(path))
        while not ((cur>>goal)&1) and ck<budget:
            p=bfs(cur)
            if p is None: return {'status':'abstain','plan':attempts,'checks':ck}
            ri=p[0]; ok,ns=hc.kernel_apply(cur,raw_rules[ri],DESC); ck+=1; attempts.append(ri)
            if not ok: bad.add((cur,ri)); continue
            if mg[cur][ri]!=ns: bad.add((cur,ri))
            cur=ns
        if (cur>>goal)&1: return {'status':'success','plan':attempts,'checks':ck}
        return {'status':'abstain','plan':attempts,'checks':ck}
    plans=[]
    for start,goal,path in tasks:
        rec=py_plan(start,goal)
        plans.append((start,goal,rec['plan'],path,rec['status']))
    obs['plan_success']=sum(1 for p in plans if p[4]=='success')/len(plans)
    obs['plan_checks_match_oracle']=all(len(p[2])==len(p[3]) for p in plans)
    # Build DLM facts/rules/proof trees
    # DLM rule body = premises atom ids + guard atom id
    dlm_rules_data=[]
    for ri,(pm,head,guard,arity) in enumerate(raw_rules):
        prems=[a for a in range(N) if (pm>>a)&1]
        body=prems+[guard]
        dlm_rules_data.append((ri,head,body))
    def facts_for(state):
        return [(a,a,1) for a in range(N) if (state>>a)&1]  # fact id=atom id
    def proof_for_plan(state,plan):
        # returns proof tree for derived atoms; assumes valid plan
        cur=state
        proof_of={a:['given',a] for a in range(N) if (state>>a)&1}
        for ri in plan:
            pm,head,guard,arity=raw_rules[ri]
            body=[a for a in range(N) if (pm>>a)&1]+[guard]
            kids=[proof_of[a] for a in body]
            node=['rule',ri,kids]
            proof_of[head]=node
            cur|=1<<head
        return cur,proof_of
    def proof_sexp(node):
        if node[0]=='given': return "(list 'pf-given "+str(node[1])+")"
        return "(list 'pf-rule "+str(node[1])+" (list "+' '.join(proof_sexp(k) for k in node[2])+"))"
    def rule_sexp(r):
        rid,head,body=r
        return "(mk-rule "+str(rid)+" "+str(head)+" "+fmt_atom_list(body)+" 1)"
    cases=[]; dpp_cases=[]; tampered=[]
    for pid,(start,goal,plan,path,status) in enumerate(plans):
        cur,proof_of=proof_for_plan(start,plan)
        assert (cur>>goal)&1
        proof=proof_of[goal]
        facts=facts_for(start)
        cases.append((pid,goal,facts,dlm_rules_data,proof))
        dpp_cases.append((pid,goal,facts,dlm_rules_data,12))
        if pid<8:
            # tamper A: drop last child of root if rule node
            if proof[0]=='rule' and len(proof[2])>0:
                bad=list(proof); bad[2]=proof[2][:-1]; bad=['rule',proof[1],bad[2]]
                tampered.append((1000+pid,goal,facts,dlm_rules_data,bad))
            # tamper B: change first given leaf fact id (if any)
            def tamper_given(node):
                if node[0]=='given': return ['given',(node[1]+1)%N]
                return ['rule',node[1],[tamper_given(k) for k in node[2]]]
            bg=tamper_given(proof)
            # only use if actually changed (task proof has given)
            if bg!=proof:
                tampered.append((2000+pid,goal,facts,dlm_rules_data,bg))
    # ensure 8 negatives
    tampered=tampered[:8]
    obs['n_positive']=len(cases); obs['n_negative']=len(tampered)
    # Write Maru data and run DLM proof kernel
    lines=['(define DP-CASES (list']
    for cid,goal,facts,rules_d,proof in cases+tampered:
        fsexp='(list '+' '.join('(mk-fact '+str(fid)+' '+str(atom)+' '+str(w)+')' for fid,atom,w in facts)+')'
        rsexp='(list '+' '.join(rule_sexp(r) for r in rules_d)+')'
        lines.append('  (list '+str(cid)+' '+str(goal)+' '+fsexp+' '+rsexp+' '+proof_sexp(proof)+')')
    lines.append('))')
    lines.append('(define DPP-CASES (list')
    for cid,goal,facts,rules_d,depth in dpp_cases:
        fsexp='(list '+' '.join('(mk-fact '+str(fid)+' '+str(atom)+' '+str(w)+')' for fid,atom,w in facts)+')'
        rsexp='(list '+' '.join(rule_sexp(r) for r in rules_d)+')'
        lines.append('  (list '+str(cid)+' '+str(goal)+' '+fsexp+' '+rsexp+' '+str(depth)+')')
    lines.append('))')
    data_path=ROOT/'data/dlm_proof_cases_0099.l'; data_path.write_text('\n'.join(lines)+'\n')
    script=ROOT/'out/tmp_dlm_proof_run.l'; script.write_text('(dp-run)\n(dpp-run)\n')
    def run_dlm(outname):
        maru_files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+maru_files+[
            str(DLM/'src/dlm/util.l'),str(DLM/'src/dlm/proof.l'),
            str(ROOT/'src/neurosym/dlm_proof_bridge.l'),str(data_path),str(script)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rc1,out1=run_dlm('dlm_proof_run1.txt'); rc2,out2=run_dlm('dlm_proof_run2.txt')
    dp={}; dpp={}
    for m in re.finditer(r'@@DP-ROW \(dp (\d+) (\d+) (\d+)\)@@',out1):
        dp[int(m.group(1))]={'ok':int(m.group(2)),'size':int(m.group(3))}
    for m in re.finditer(r'@@DPP-ROW \(dpp (\d+) (\d+) (\d+) (\d+)\)@@',out1):
        dpp[int(m.group(1))]={'found':int(m.group(2)),'ok':int(m.group(3)),'size':int(m.group(4))}
    obs['dp_rows']=len(dp); obs['dpp_rows']=len(dpp)
    pos_ids=[c[0] for c in cases]; neg_ids=[c[0] for c in tampered]
    obs['dlm_check_positive']=sum(1 for pid in pos_ids if dp.get(pid,{}).get('ok')==1)
    obs['dlm_check_negative_rejected']=sum(1 for pid in neg_ids if dp.get(pid,{}).get('ok')==0)
    obs['dlm_prover_found']=sum(1 for pid in pos_ids if dpp.get(pid,{}).get('found')==1)
    obs['dlm_prover_verified']=sum(1 for pid in pos_ids if dpp.get(pid,{}).get('ok')==1)
    checks['dlm_rc_rows']=(rc1==0 and len(dp)==len(cases)+len(tampered) and len(dpp)==len(dpp_cases))
    checks['dlm_positive_verified']=(obs['dlm_check_positive']==len(pos_ids))
    checks['dlm_negative_rejected']=(obs['dlm_check_negative_rejected']==len(neg_ids))
    checks['dlm_prover_all_verified']=(obs['dlm_prover_verified']==len(pos_ids))
    checks['deterministic']=(rc2==0 and out1==out2)
    checks['plan_success']=obs['plan_success']>=0.95 and obs['plan_checks_match_oracle']
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'DLM proof.l kernel integration: neurosym Horn plans converted to DLM FACT/RULE/PROOF trees; DLM pf-check and pf-prove-one verified in Maru runtime',
            'theory_seed':9700,'N':N,'n_rules':NR,'desc':list(DESC),'n_tasks':len(tasks),
            'n_positive':len(cases),'n_negative':len(tampered),'proof_depth':12}
    manifest={'version':'neurosym_v0.0099','runtime':'maru_v0.0029 + dlm_v0.0818 proof.l',
      'weights':{'path':'data/gated_seed9601.json','sha256':sha(ROOT/'data/gated_seed9601.json')},
      'cases_data':{'path':'data/dlm_proof_cases_0099.l','sha256':sha(data_path),'bytes':data_path.stat().st_size},
      'dlm_proof_source_sha256':sha(DLM/'src/dlm/proof.l'),
      'dlm_util_source_sha256':sha(DLM/'src/dlm/util.l'),
      'bridge_source_sha256':sha(ROOT/'src/neurosym/dlm_proof_bridge.l'),
      'bench_sha256':sha(ROOT/'tools/run_dlm_proof_bridge_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_horn_cond_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'dlm_proof_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['weights']['sha256']==sha(ROOT/'data/gated_seed9601.json'),
      manifest['cases_data']['sha256']==sha(data_path),
      manifest['dlm_proof_source_sha256']==sha(DLM/'src/dlm/proof.l'),
      manifest['dlm_util_source_sha256']==sha(DLM/'src/dlm/util.l'),
      manifest['bridge_source_sha256']==sha(ROOT/'src/neurosym/dlm_proof_bridge.l'),
      manifest['bench_sha256']==sha(ROOT/'tools/run_dlm_proof_bridge_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0099','runtime':'maru_v0.0029 + dlm_v0.0818 proof.l','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'dlm_proof_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSDP checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSDP obs',obs)
    print('G-NS-DLM-PROOF-0099','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
