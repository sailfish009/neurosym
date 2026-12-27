#!/usr/bin/env python3
"""G-NS-HK-QSTAT-0089: Maru-native kernel verification + QSTAT precision/overflow audit."""
import hashlib, json, math, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
sys.path.insert(0,str(ROOT/'tools'))
import run_transfer_bench as tb
import run_lrtm_q16_bench as qb

Q=65536
def qb_mul(a,b,bits):
    s=1<<bits; half=1<<(bits-1)
    x=a*b
    if x>=0: return (x+half)//s
    return -((-x+half)//s)
def qb_val(v,bits): return int(round(v*(1<<bits)))
def make_lut_bits(bits):
    return [qb_val(math.tanh(-4.0+i/128.0),bits) for i in range(1025)]
def forward_bits(x,W1,b1,W2,b2,lut,bits):
    s=1<<bits
    xq=[v*s for v in x]
    raw=[]
    accmax=0
    for i in range(len(W1)):
        acc=0
        for j in range(len(xq)): acc+=W1[i][j]*xq[j]
        accmax=max(accmax,abs(acc))
        pre=sum(qb_mul(W1[i][j],xq[j],bits) for j in range(len(xq)))+b1[i]
        raw.append(pre)
    h=[]
    for a in raw:
        v=max(-4*s,min(4*s,a)); idx=((v+4*s)*128)//s
        h.append(lut[idx])
    z=[]
    for o in range(len(W2)):
        acc=sum(W2[o][i]*h[i] for i in range(len(h)))
        accmax=max(accmax,abs(acc))
        s2=b2[o]+sum(qb_mul(W2[o][i],h[i],bits) for i in range(len(h)))
        z.append(s2)
    return z,accmax,h,raw

def main():
    t0=time.time(); checks={}; obs={}
    wpath=ROOT/'data/rel_transition_4disk_seed8701.json'
    W=json.loads(wpath.read_text()); W1f=W['W1'];b1f=W['b1'];W2f=W['W2'];b2f=W['b2']
    lut16=qb.make_tanh_lut()
    W1_16=[[qb.q16(v) for v in r] for r in W1f]; b1_16=[qb.q16(v) for v in b1f]
    W2_16=[[qb.q16(v) for v in r] for r in W2f]; b2_16=[qb.q16(v) for v in b2f]
    # QSTAT over all 5-disk disk rows (243*6*5=7290)
    states5,sidx5=tb.get_states(5); rows5=[]
    for sid,st in enumerate(states5):
        for ai,a in enumerate(tb.ACTIONS):
            for d in range(5):
                rows5.append([int(v) for v in tb.disk_features(st,a,d)])
    max_pre=max_logit=max_acc=max_abs_h=0; min_margin=10**18; margin_leq1=0
    q16_logits={}; margin_hist=[]
    # group by (sid,ai,d) order equals row index
    idx=0
    for sid,st in enumerate(states5):
        for ai,a in enumerate(tb.ACTIONS):
            logs=[]
            for d in range(5):
                x=rows5[idx]; idx+=1
                z,accmax,h,raw=forward_bits(x,W1_16,b1_16,W2_16,b2_16,lut16,16)
                q16_logits[(sid,ai,d)]=z
                max_acc=max(max_acc,accmax)
                max_pre=max(max_pre,max(abs(v) for v in raw))
                max_abs_h=max(max_abs_h,max(abs(v) for v in h))
                max_logit=max(max_logit,max(abs(v) for v in z))
                logs.append(z)
                zs=sorted(z,reverse=True); marg=zs[0]-zs[1]
                min_margin=min(min_margin,marg); margin_hist.append(marg)
                if marg<=1: margin_leq1+=1
    obs['qstat']={'rows':len(rows5),'max_abs_raw_dot_acc':max_acc,'max_abs_preact':max_pre,
                  'max_abs_hidden':max_abs_h,'max_abs_logit':max_logit,'min_top1_top2_margin':min_margin,
                  'rows_margin_le_1':margin_leq1,'int64_max':2**63-1,'int32_max':2**31-1}
    checks['qstat_int64_safe']=max_acc < 2**62
    checks['qstat_int32_logit_safe']=max_logit < 2**31
    checks['qstat_positive_margin']=min_margin>0
    # transition accuracy / pred agreement Q16 vs float over 5-disk transitions
    pred_q={}; pred_f={}
    for disks in [3,4,5]:
        pass
    cq=cf=ag=tot=0; trans_counts={}
    for disks in [4,5]:
        states,_=tb.get_states(disks); corq=corf=agree=t=0
        for sid,st in enumerate(states):
            for ai,a in enumerate(tb.ACTIONS):
                nxt=tb.oracle_next(st,a); tgt=nxt if nxt is not None else st
                qp=[]; fp=[]
                for d in range(disks):
                    x=[int(v) for v in tb.disk_features(st,a,d)]
                    if disks==5:
                        zq=q16_logits[(sid,ai,d)]
                    else:
                        zq,_,_,_=forward_bits(x,W1_16,b1_16,W2_16,b2_16,lut16,16)
                    zf=qb.forward_float(x,W1f,b1f,W2f,b2f)
                    qp.append(max(range(3),key=lambda k:zq[k])); fp.append(max(range(3),key=lambda k:zf[k]))
                    if qp[-1]==fp[-1]: agree+=1
                    t+=1
                if tuple(qp)==tgt: corq+=1
                if tuple(fp)==tgt: corf+=1
        trans_counts[disks]={'q16_acc':corq/(len(states)*len(tb.ACTIONS)),'float_acc':corf/(len(states)*len(tb.ACTIONS)),'disk_agree':agree/t}
    obs['transition_q16_float']=trans_counts
    checks['q16_4d_acc']=trans_counts[4]['q16_acc']>=0.999
    checks['q16_5d_acc']=trans_counts[5]['q16_acc']>=0.999
    checks['q16_float_agree']=trans_counts[4]['disk_agree']>=0.999 and trans_counts[5]['disk_agree']>=0.999
    # lower precision sweep on 5-disk (transition accuracy, then planning for each b)
    states5,sidx5=tb.get_states(5); dmat5,_=tb.all_pairs(5)
    rng=random.Random(8700); ood=[]
    while len(ood)<40:
        s=rng.randrange(len(states5)); gg=rng.randrange(len(states5)); d=dmat5[s][gg]
        if 12<=d<=20: ood.append((s,gg,d))
    sweep={}
    for bits in [16,14,12,10,8,6]:
        s=1<<bits
        W1b=[[qb_val(v,bits) for v in r] for r in W1f]; b1b=[qb_val(v,bits) for v in b1f]
        W2b=[[qb_val(v,bits) for v in r] for r in W2f]; b2b=[qb_val(v,bits) for v in b2f]
        lutb=make_lut_bits(bits)
        cor=0; total=0; mg={}
        # evaluate transitions and build model graph
        for sid,st in enumerate(states5):
            for ai,a in enumerate(tb.ACTIONS):
                pred=[]
                for d in range(5):
                    x=[int(v) for v in tb.disk_features(st,a,d)]
                    z,_,_,_=forward_bits(x,W1b,b1b,W2b,b2b,lutb,bits)
                    pred.append(max(range(3),key=lambda k:z[k]))
                ns=tuple(pred); tgt=tb.oracle_next(st,a); tgt=tgt if tgt is not None else st
                if ns==tgt: cor+=1
                total+=1
                if ns!=st: mg.setdefault(sid,[]).append((ai,sidx5[ns]))
        acc=cor/total
        succ=chks=0
        for s0,g0,d0 in ood:
            plan=tb.model_plan_from_graph(mg,s0,g0)
            if plan is not None:
                ok,c,r=tb.kernel_verify_plan(states5[s0],plan,states5[g0],22)
                if ok: succ+=1; chks+=c
        sweep[bits]={'transition_acc':acc,'plan_success':succ/len(ood),'plan_checks':chks/max(1,succ)}
    obs['precision_sweep']=sweep
    # Q16 planning (from Q16 logits graph)
    mg16={}
    for sid,st in enumerate(states5):
        edges=[]
        for ai,a in enumerate(tb.ACTIONS):
            ns=tuple(max(range(3),key=lambda k:q16_logits[(sid,ai,d)][k]) for d in range(5))
            if ns!=st: edges.append((ai,sidx5[ns]))
        mg16[sid]=edges
    valid_plans=[]; succ=chks=opt=0
    for si,(s0,g0,d0) in enumerate(ood):
        plan=tb.model_plan_from_graph(mg16,s0,g0)
        ok,c,r=tb.kernel_verify_plan(states5[s0],plan,states5[g0],22) if plan is not None else (False,0,'none')
        if ok: succ+=1; chks+=c
        opt+=d0
        valid_plans.append({'pid':si,'start':list(states5[s0]),'goal':list(states5[g0]),'plan':[tb.ACTIONS.index(a) for a in plan] if plan else [],
                            'oracle_dist':d0,'py_ok':ok,'py_checks':c,'py_reason':r})
    obs['q16_plan']={'success':succ/len(ood),'mean_checks':chks/max(1,succ),'oracle_opt':opt/len(ood)}
    checks['q16_plan_success']=succ==len(ood)
    checks['q16_plan_near_optimal']=chks/max(1,succ)<=opt/len(ood)+1.0
    # build negative tampered plans (pid 1000..)
    negs=[]; pid=1000
    # truncations
    for p in valid_plans:
        if len(p['plan'])>=2:
            bad=p['plan'][:-1]
            ok,c,r=tb.kernel_verify_plan(tuple(p['start']), [tb.ACTIONS[ai] for ai in bad], tuple(p['goal']), 22)
            # must be rejected; if trunc still reaches goal? unlikely; keep only rejected
            if not ok:
                negs.append({'pid':pid,'start':p['start'],'goal':p['goal'],'plan':bad,'kind':'truncated','py_ok':ok,'py_checks':c,'py_reason':r}); pid+=1
            if len(negs)>=10: break
    # illegal actions / tamper
    for p in valid_plans:
        if len(negs)>=16: break
        # find first invalid action at some state; easiest replace first action with an action that is invalid at start
        start=tuple(p['start'])
        bad_ai=None
        for ai,a in enumerate(tb.ACTIONS):
            ok1,_=tb.kernel_step(start,a)
            if not ok1: bad_ai=ai; break
        if bad_ai is not None:
            bad=[bad_ai]+p['plan'][1:] if p['plan'] else [bad_ai]
            ok,c,r=tb.kernel_verify_plan(start,[tb.ACTIONS[ai] for ai in bad],tuple(p['goal']),22)
            if not ok:
                negs.append({'pid':pid,'start':p['start'],'goal':p['goal'],'plan':bad,'kind':'illegal','py_ok':ok,'py_checks':c,'py_reason':r}); pid+=1
    obs['n_valid_plans']=len(valid_plans); obs['n_negative_plans']=len(negs)
    # write Maru plans data and run kernel
    lines=['(define HK-PLANS (list']
    for p in valid_plans+negs:
        lines.append('  (list '+str(p['pid'])+' (list '+' '.join(map(str,p['start']))+') (list '+' '.join(map(str,p['goal']))+') (list '+' '.join(map(str,p['plan']))+'))')
    lines.append('))')
    data_path=ROOT/'data/hanoi_plans_0089.l'; data_path.write_text('\n'.join(lines)+'\n')
    script=ROOT/'out/tmp_hk_run.l'; script.write_text('(hk-run)\n')
    def run_maru(outname):
        files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/hanoi_kernel.l'),str(data_path),str(script)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rc1,out1=run_maru('hk_run1.txt'); rc2,out2=run_maru('hk_run2.txt')
    mrows={}
    for m in re.finditer(r'@@HK-ROW \(hk (\d+) (\d+) (\d+) (\d+)\)@@',out1):
        mrows[int(m.group(1))]=[int(m.group(2)),int(m.group(3)),int(m.group(4))]
    exp={p['pid']:[p['py_checks'],1 if p['py_ok'] else 0,0 if p['py_ok'] else (1 if p['py_reason']=='illegal' else 2)] for p in valid_plans+negs}
    checks['maru_kernel_rc_rows']=(rc1==0 and len(mrows)==len(exp))
    checks['maru_kernel_agrees_python']=(mrows==exp)
    valid_ids=[p['pid'] for p in valid_plans]; neg_ids=[p['pid'] for p in negs]
    checks['maru_valid_all_ok']=all(mrows.get(pid,[0,0,9])[1]==1 for pid in valid_ids)
    checks['maru_neg_all_reject']=all(mrows.get(pid,[0,1,0])[1]==0 for pid in neg_ids)
    checks['maru_kernel_deterministic']=(rc2==0 and out1==out2)
    obs['maru_kernel']={'valid':len(valid_ids),'negative':len(neg_ids),'rows':len(mrows),
                        'valid_ok':sum(1 for pid in valid_ids if mrows.get(pid,[0,0,9])[1]==1),
                        'neg_reject':sum(1 for pid in neg_ids if mrows.get(pid,[0,1,0])[1]==0)}
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'Maru-native Hanoi kernel verifier over Q16-LRTM OOD plans + QSTAT audit (int64/int32 bounds, min margin, Qb precision sweep)',
            'precision_sweep_bits':[16,14,12,10,8,6],'valid_plans':len(valid_ids),'negative_plans':len(neg_ids),'kernel_actions':tb.ACTIONS}
    manifest={'version':'neurosym_v0.0089','runtime':'maru_v0.0029 native kernel + Python QSTAT',
      'weights':{'path':'data/rel_transition_4disk_seed8701.json','sha256':sha(wpath)},
      'plans_data':{'path':'data/hanoi_plans_0089.l','sha256':sha(data_path),'bytes':data_path.stat().st_size},
      'kernel_source_sha256':sha(ROOT/'src/neurosym/hanoi_kernel.l'),
      'bench_sha256':sha(ROOT/'tools/run_kernel_qstat_bench.py'),
      'base_q16_manifest_sha256':sha(ROOT/'../neurosym_v0.0088/out/lrtm_q16_manifest.json') if (ROOT/'../neurosym_v0.0088/out/lrtm_q16_manifest.json').exists() else 'missing',
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'hk_qstat_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['weights']['sha256']==sha(wpath),manifest['plans_data']['sha256']==sha(data_path),
      manifest['kernel_source_sha256']==sha(ROOT/'src/neurosym/hanoi_kernel.l'),manifest['bench_sha256']==sha(ROOT/'tools/run_kernel_qstat_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0089','runtime':'maru_v0.0029 native kernel + Python QSTAT','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'hk_qstat_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSHK checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSHK qstat',obs['qstat'])
    print('NSHK sweep',sweep)
    print('NSHK maru',obs['maru_kernel'],'q16_plan',obs['q16_plan'],'elapsed',obs['elapsed_s'])
    print('G-NS-HK-QSTAT-0089','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
