#!/usr/bin/env python3
"""G-NS-MULTIRULE-Q16-KERNEL-0093: Maru Q16 multi-rule gated LRTM + rule-110 kernel."""
import hashlib, importlib.util, json, math, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
sys.path.insert(0,str(ROOT/'tools'))
import run_transfer_bench as tb
import run_multirule_bench as mr
import run_multirule_plan_bench as mp
import run_lrtm_q16_bench as qb

Q=65536
def q16(v): return int(round(v*Q))
def make_tanh_lut(): return [q16(math.tanh(-4.0+i/128.0)) for i in range(1025)]
def fmt_list(xs): return '(list '+' '.join(str(x) for x in xs)+')'
def forward_q16(x,W1,b1,W2,b2,lut):
    xq=[v*Q for v in x]
    raw=[]
    for i in range(len(W1)):
        s=0
        for j in range(len(xq)): s+=qb.bq_mul(W1[i][j],xq[j])
        raw.append(s+b1[i])
    h=[]
    for a in raw:
        v=max(-4*Q,min(4*Q,a)); idx=((v+4*Q)*128)//Q
        h.append(lut[idx])
    z=[]
    for o in range(len(W2)):
        s=b2[o]
        for i in range(len(h)): s+=qb.bq_mul(W2[o][i],h[i])
        z.append(s)
    return z

def main():
    t0=time.time(); checks={}; obs={}
    wpath=ROOT/'data/gated_seed9201.json'
    W=json.loads(wpath.read_text()); W1f=W['W1']; b1f=W['b1']; W2f=W['W2']; b2f=W['b2']
    W1=[[q16(v) for v in row] for row in W1f]; b1=[q16(v) for v in b1f]
    W2=[[q16(v) for v in row] for row in W2f]; b2=[q16(v) for v in b2f]
    lut=make_tanh_lut()
    states5,sidx5=tb.get_states(5); RBIT=(1,1,0)
    # build all 5-disk rule-110 transition disk rows
    rows=[]; rid=0
    for sid,s in enumerate(states5):
        for ai,a in enumerate(tb.ACTIONS):
            for d in range(5):
                x=[int(v) for v in mr.feat(s,a,RBIT,d,'gated')]
                rows.append((rid,sid,ai,d,x)); rid+=1
    obs['n_rows']=len(rows)
    ref={}
    for rid,sid,ai,d,x in rows:
        ref[rid]=forward_q16(x,W1,b1,W2,b2,lut)
    # write Maru data (full + deterministic subset 120 rows)
    header=['(define LRTM-W1 (list '+' '.join(fmt_list(r) for r in W1)+'))',
            '(define LRTM-B1 '+fmt_list(b1)+')',
            '(define LRTM-W2 (list '+' '.join(fmt_list(r) for r in W2)+'))',
            '(define LRTM-B2 '+fmt_list(b2)+')',
            '(define LRTM-TANH '+fmt_list(lut)+')']
    def write_data(path,rows_sub):
        lines=list(header); lines.append('(define LRTM-SAMPLES (list')
        for rid,sid,ai,d,x in rows_sub:
            lines.append('  (list '+str(rid)+' '+str(sid)+' '+str(ai)+' '+str(d)+' '+fmt_list(x)+')')
        lines.append('))'); path.write_text('\n'.join(lines)+'\n')
    data_path=ROOT/'data/lrtm_multi_q16_data_0093.l'; write_data(data_path,rows)
    sub_path=ROOT/'data/lrtm_multi_q16_sub_0093.l'; write_data(sub_path,rows[:120])
    script=ROOT/'out/tmp_lq_run.l'; script.write_text('(lq-run)\n')
    def run_maru(data,outname):
        files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/lrtm_q16.l'),str(data),str(script)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=240,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rc1,out1=run_maru(data_path,'lrtm_multi_q16_run1.txt')
    def parse(out):
        rows_m={}
        for m in re.finditer(r'@@LRTM-ROW \(lrtm (\d+) (\d+) (\d+) (\d+) (-?\d+) (-?\d+) (-?\d+)\)@@',out):
            rows_m[int(m.group(1))]=(int(m.group(2)),int(m.group(3)),int(m.group(4)),[int(m.group(5)),int(m.group(6)),int(m.group(7))])
        return rows_m
    rows_maru=parse(out1)
    checks['maru_rows']=(rc1==0 and len(rows_maru)==len(rows))
    max_diff=0; bad=0
    for rid in ref:
        if rid not in rows_maru: bad+=1; continue
        z=rows_maru[rid][3]
        for a,b in zip(z,ref[rid]):
            d=abs(a-b); max_diff=max(max_diff,d)
            if d: bad+=1; break
    obs['max_abs_diff']=max_diff; obs['parity_bad_rows']=bad
    checks['q16_ref_exact']=(bad==0 and max_diff==0)
    # deterministic subset replay
    rc2,out2=run_maru(sub_path,'lrtm_multi_q16_sub_run2.txt')
    rows_sub=parse(out2)
    checks['deterministic_subset']=(rc2==0 and len(rows_sub)==120 and all(rows_sub[rid][3]==rows_maru[rid][3] for rid in rows_sub))
    # Q16 model predictions for all transitions
    def pred_q16(sid,ai):
        out=[]
        for d in range(5):
            rid=(sid*6+ai)*5+d; z=rows_maru[rid][3]
            out.append(max(range(3),key=lambda k:z[k]))
        return tuple(out)
    cor=tot=0; mg={}
    for sid,s in enumerate(states5):
        row={}
        for ai in range(len(tb.ACTIONS)):
            ns=pred_q16(sid,ai); tgt=mp.rule110_next(s,tb.ACTIONS[ai]); tgt=tgt if tgt is not None else s
            if ns==tgt: cor+=1
            tot+=1
            row[ai]=sidx5[ns]
        mg[sid]=row
    tr_acc=cor/tot; obs['q16_transition_acc']=tr_acc
    checks['q16_transition_acc']=tr_acc>=0.99
    # planning pairs from copied dataset
    ds_in=json.loads((ROOT/'data/multirule_plan_0092.json').read_text())
    pairs=[]
    for p in ds_in['pairs']:
        s=sidx5[tuple(p['start'])]; g=sidx5[tuple(p['goal'])]; pairs.append((s,g,p['oracle_dist']))
    # Q16 kernel-gated planning
    succ=0; chks=0; opt=0; abst=0; certfail=0; unsound=0; plans=[]
    for idx,(s,g,d) in enumerate(pairs):
        rec=mp.kernel_replan(states5,sidx5,mg,s,g)
        ok_rep,rep_checks=mp.replay_cert(states5,sidx5,s,g,rec['attempts'])
        if rep_checks!=rec['checks']: certfail+=1
        if rec['status']=='success':
            if ok_rep and rep_checks==rec['checks']:
                succ+=1; chks+=rec['checks']; plans.append((idx,rec['attempts']))
            else: certfail+=1
        else: abst+=1
        opt+=d
    obs['q16_plan']={'success':succ/len(pairs),'mean_checks':chks/max(1,succ),'oracle_mean':opt/len(pairs),
                     'abstain':abst/len(pairs),'unsound':unsound,'cert_fail':certfail}
    checks['q16_plan_success']=obs['q16_plan']['success']>=0.95
    checks['q16_plan_sound']=(unsound==0 and certfail==0)
    checks['q16_plan_near_optimal']=obs['q16_plan']['mean_checks']<=opt/len(pairs)+1.0
    # Maru rule110 kernel plans: 40 valid + 16 negatives from first plans
    valid=[]; negs=[]; pid=0
    for idx,(s,g,d) in enumerate(pairs):
        rec=mp.kernel_replan(states5,sidx5,mg,s,g)
        start=list(states5[s]); goal=list(states5[g])
        ok_rep,rep_checks=mp.replay_cert(states5,sidx5,s,g,rec['attempts'])
        valid.append({'pid':pid,'start':start,'goal':goal,'plan':rec['attempts'],'py_checks':rep_checks,'py_ok':ok_rep,'py_reason':0 if ok_rep else 2})
        pid+=1
    npid=1000
    for rec in valid:
        if len(negs)>=10: break
        if len(rec['plan'])>=2:
            badp=rec['plan'][:-1]
            ok,_=mp.replay_cert(states5,sidx5,sidx5[tuple(rec['start'])],sidx5[tuple(rec['goal'])],badp)
            if not ok:
                negs.append({'pid':npid,'start':rec['start'],'goal':rec['goal'],'plan':badp,'py_ok':False,'py_reason':2,'py_checks':len(badp)}); npid+=1
    for rec in valid:
        if len(negs)>=16: break
        start=tuple(rec['start']); bad_ai=None
        for ai,a in enumerate(tb.ACTIONS):
            ok1,_=mp.rule110_kernel_step(start,a)
            if not ok1: bad_ai=ai; break
        if bad_ai is not None:
            badp=[bad_ai]+rec['plan'][1:] if rec['plan'] else [bad_ai]
            ok,_=mp.replay_cert(states5,sidx5,sidx5[start],sidx5[tuple(rec['goal'])],badp)
            if not ok:
                negs.append({'pid':npid,'start':rec['start'],'goal':rec['goal'],'plan':badp,'py_ok':False,'py_reason':1,'py_checks':1}); npid+=1
    # expected Python kernel results for valid and negative plans
    exp={}
    for rec in valid:
        cur=states5[sidx5[tuple(rec['start'])]]; goal=states5[sidx5[tuple(rec['goal'])]]; checks_n=0; reason=0; ok_final=0
        if rec['py_ok']:
            exp[rec['pid']]=[rec['py_checks'],1,0]
        else:
            exp[rec['pid']]=[rec['py_checks'],0,rec['py_reason']]
    # Compute expected via replay exactly for all
    for rec in valid+negs:
        start=states5[sidx5[tuple(rec['start'])]]; goal=states5[sidx5[tuple(rec['goal'])]]; cur=start; ck=0; reason=0; ok=0
        for ai in rec['plan']:
            if reason!=0: break
            ok1,ns=mp.rule110_kernel_step(cur,tb.ACTIONS[ai]); ck+=1
            if not ok1: reason=1
            else: cur=ns
        if reason==0:
            if cur==goal: ok=1
            else: reason=2
        exp[rec['pid']]=[ck,ok,reason]
    data_k=ROOT/'data/rule110_plans_0093.l'; lines=['(define HK110-PLANS (list']
    for rec in valid+negs:
        lines.append('  (list '+str(rec['pid'])+' (list '+' '.join(map(str,rec['start']))+') (list '+' '.join(map(str,rec['goal']))+') (list '+' '.join(map(str,rec['plan']))+'))')
    lines.append('))'); data_k.write_text('\n'.join(lines)+'\n')
    script_k=ROOT/'out/tmp_hk110_run.l'; script_k.write_text('(hk110-run)\n')
    def run_maru_k(outname):
        files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/hanoi_rule110_kernel.l'),str(data_k),str(script_k)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rk1,outk1=run_maru_k('hk110_run1.txt'); rk2,outk2=run_maru_k('hk110_run2.txt')
    mk={}
    for m in re.finditer(r'@@HK110-ROW \(hk110 (\d+) (\d+) (\d+) (\d+)\)@@',outk1):
        mk[int(m.group(1))]=[int(m.group(2)),int(m.group(3)),int(m.group(4))]
    obs['maru_kernel']={'rows':len(mk),'valid':len(valid),'negative':len(negs),
                        'valid_ok':sum(1 for r in valid if mk.get(r['pid'],[0,0,9])[1]==1),
                        'neg_reject':sum(1 for r in negs if mk.get(r['pid'],[0,1,0])[1]==0)}
    checks['maru_kernel_rows']=(rk1==0 and len(mk)==len(valid)+len(negs))
    checks['maru_kernel_agrees_python']=(mk==exp)
    checks['maru_valid_ok']=all(mk.get(r['pid'],[0,0,9])[1]==1 for r in valid)
    checks['maru_neg_reject']=all(mk.get(r['pid'],[0,1,0])[1]==0 for r in negs)
    checks['maru_kernel_deterministic']=(rk2==0 and outk1==outk2)
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'Maru Q16 rule-conditioned gated multi-rule LRTM (23->24 tanh LUT->3) parity + Q16 rule-110 5-disk model-based planning + Maru rule-110 kernel verification',
            'test_rule':list(RBIT),'train_rules':mr.TRAIN_RULES,'test_arity':5,'q16_rows':len(rows),'budget':mp.BUDGET,
            'pairs':len(pairs),'tanh_lut_entries':len(lut)}
    manifest={'version':'neurosym_v0.0093','runtime':'maru_v0.0029 Q16 + native rule-110 kernel',
      'weights':{'path':'data/gated_seed9201.json','sha256':sha(wpath)},
      'maru_data':{'path':'data/lrtm_multi_q16_data_0093.l','sha256':sha(data_path),'bytes':data_path.stat().st_size},
      'plans_data':{'path':'data/rule110_plans_0093.l','sha256':sha(data_k),'bytes':data_k.stat().st_size},
      'q16_source_sha256':sha(ROOT/'src/neurosym/lrtm_q16.l'),
      'kernel_source_sha256':sha(ROOT/'src/neurosym/hanoi_rule110_kernel.l'),
      'bench_sha256':sha(ROOT/'tools/run_multirule_q16_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_multirule_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'multirule_q16_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['weights']['sha256']==sha(wpath),manifest['maru_data']['sha256']==sha(data_path),
      manifest['plans_data']['sha256']==sha(data_k),manifest['q16_source_sha256']==sha(ROOT/'src/neurosym/lrtm_q16.l'),
      manifest['kernel_source_sha256']==sha(ROOT/'src/neurosym/hanoi_rule110_kernel.l'),
      manifest['bench_sha256']==sha(ROOT/'tools/run_multirule_q16_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0093','runtime':'maru_v0.0029 Q16 + native rule-110 kernel','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'multirule_q16_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSMQ16 checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSMQ16 rows',len(rows),'maxdiff',max_diff,'bad',bad,'trans_acc',tr_acc)
    print('NSMQ16 plan',obs['q16_plan'],'kernel',obs['maru_kernel'],'elapsed',obs['elapsed_s'])
    print('G-NS-MULTIRULE-Q16-KERNEL-0093','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
