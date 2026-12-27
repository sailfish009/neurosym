#!/usr/bin/env python3
"""G-NS-LRTM-Q16-PARITY-0088: Maru Q16 forward parity + kernel-verified planning."""
import hashlib, json, math, os, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
sys.path.insert(0,str(ROOT/'tools'))
import run_transfer_bench as tb

Q=65536
def q16(v): return int(round(v*Q))
def bq_mul(a,b):
    x=a*b
    if x>=0: return (x+32768)//Q
    return -((-x+32768)//Q)
def make_tanh_lut():
    return [q16(math.tanh(-4.0+i/128.0)) for i in range(1025)]
def fmt_list(xs): return '(list '+' '.join(str(x) for x in xs)+')'
def fmt_nested(mat): return '(list '+' '.join(fmt_list(r) for r in mat)+')'

def forward_q16(x,w1,b1,w2,b2,lut):
    xq=[v*Q for v in x]
    raw=[]
    for i in range(len(w1)):
        s=0
        for j in range(len(xq)): s+=bq_mul(w1[i][j],xq[j])
        raw.append(s+b1[i])
    h=[]
    for a in raw:
        v=max(-4*Q,min(4*Q,a)); idx=(v+4*Q)//512
        h.append(lut[idx])
    z=[]
    for o in range(len(w2)):
        s=b2[o]
        for i in range(len(h)): s+=bq_mul(w2[o][i],h[i])
        z.append(s)
    return z

def forward_float(x,W1,b1,W2,b2):
    h=[math.tanh(sum(W1[i][j]*x[j] for j in range(len(x)))+b1[i]) for i in range(len(W1))]
    z=[sum(W2[o][i]*h[i] for i in range(len(h)))+b2[o] for o in range(len(W2))]
    return z

def main():
    t0=time.time(); checks={}; obs={}
    # load fixed v0087 model weights (copied artifact)
    wpath=ROOT/'data/rel_transition_4disk_seed8701.json'
    W=json.loads(wpath.read_text())
    W1f=W['W1']; b1f=W['b1']; W2f=W['W2']; b2f=W['b2']
    W1=[[q16(v) for v in row] for row in W1f]; b1=[q16(v) for v in b1f]
    W2=[[q16(v) for v in row] for row in W2f]; b2=[q16(v) for v in b2f]
    lut=make_tanh_lut()
    # build rows for all 4-disk and 5-disk transitions (all disk rows)
    rows=[]; rid=0; meta={}
    for disks in [4,5]:
        states,_=tb.get_states(disks)
        for sid,st in enumerate(states):
            for ai,a in enumerate(tb.ACTIONS):
                for d in range(disks):
                    x=[int(v) for v in tb.disk_features(st,a,d)]
                    rows.append((rid,disks,sid,ai,d,x))
                    meta[rid]=(disks,sid,ai,d,x)
                    rid+=1
    obs['n_rows']=len(rows); obs['n_rows_4d']=sum(1 for r in rows if r[1]==4); obs['n_rows_5d']=sum(1 for r in rows if r[1]==5)
    # independent python Q16 reference for all rows
    ref={}
    for rid,disks,sid,ai,d,x in rows:
        ref[rid]=forward_q16(x,W1,b1,W2,b2,lut)
    # write Maru data file
    lines=['(define LRTM-W1 (list '+' '.join(fmt_list(r) for r in W1)+'))',
           '(define LRTM-B1 '+fmt_list(b1)+')',
           '(define LRTM-W2 (list '+' '.join(fmt_list(r) for r in W2)+'))',
           '(define LRTM-B2 '+fmt_list(b2)+')',
           '(define LRTM-TANH '+fmt_list(lut)+')',
           '(define LRTM-SAMPLES (list']
    for rid,disks,sid,ai,d,x in rows:
        lines.append('  (list '+str(rid)+' '+str(sid)+' '+str(ai)+' '+str(d)+' '+fmt_list(x)+')')
    lines.append('))')
    data_path=ROOT/'data/lrtm_q16_data_0088.l'; data_path.write_text('\n'.join(lines)+'\n')
    script=ROOT/'out/tmp_lrtm_q16_run.l'; script.write_text('(lq-run)\n')
    def run_maru(outname):
        maru_files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+maru_files+[str(ROOT/'src/neurosym/lrtm_q16.l'),str(data_path),str(script)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=240,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or '')
        (OUT/outname).write_text(out)
        return p.returncode,out
    rc1,out1=run_maru('lrtm_q16_run1.txt')
    rows_maru={}
    for m in re.finditer(r'@@LRTM-ROW \(lrtm (\d+) (\d+) (\d+) (\d+) (-?\d+) (-?\d+) (-?\d+)\)@@',out1):
        rid=int(m.group(1)); z=[int(m.group(5)),int(m.group(6)),int(m.group(7))]
        rows_maru[rid]=(int(m.group(2)),int(m.group(3)),int(m.group(4)),z)
    checks['maru_rc0_rows']=(rc1==0 and len(rows_maru)==len(rows))
    max_diff=0; bad_rows=0
    for rid in ref:
        if rid not in rows_maru: bad_rows+=1; continue
        z=rows_maru[rid][3]
        for a,b in zip(z,ref[rid]):
            d=abs(a-b); max_diff=max(max_diff,d)
            if d: bad_rows+=1; break
    obs['max_abs_diff']=max_diff; obs['parity_bad_rows']=bad_rows
    checks['q16_ref_exact']=(bad_rows==0 and max_diff==0)
    # deterministic replay (second Maru run)
    rc2,out2=run_maru('lrtm_q16_run2.txt')
    checks['deterministic']=(rc2==0 and out1==out2)
    # reconstruct Q16 predicted next states for all 4/5-disk transitions
    def pred_state_from_z(disks,sid,ai,pick):
        states,_=tb.get_states(disks); st=states[sid]; a=tb.ACTIONS[ai]
        out=[]
        for d in range(disks):
            # find row rid for (disks,sid,ai,d)
            out.append(pick(disks,sid,ai,d))
        return tuple(out)
    # build mapping row by disk
    def get_z(disks,sid,ai,d):
        # locate via formula ordering: rows generated disks loop, then sid, ai, d
        # use meta search dict
        return row_index[(disks,sid,ai,d)]
    row_index={}
    rid=0
    for disks in [4,5]:
        states,_=tb.get_states(disks)
        for sid,st in enumerate(states):
            for ai,a in enumerate(tb.ACTIONS):
                for d in range(disks):
                    row_index[(disks,sid,ai,d)]=rid; rid+=1
    def pred_float_state(st,a):
        out=[]
        for d in range(len(st)):
            x=tb.disk_features(st,a,d); z=forward_float(x,W1f,b1f,W2f,b2f); out.append(max(range(3),key=lambda k:z[k]))
        return tuple(out)
    def pred_q16_state(st,a,disks,sid,ai):
        out=[]
        for d in range(disks):
            rid=row_index[(disks,sid,ai,d)]; z=rows_maru[rid][3]
            out.append(max(range(3),key=lambda k:z[k]))
        return tuple(out)
    acc={}
    for disks in [4,5]:
        states,_=tb.get_states(disks); cor_q=0; cor_f=0; pred_agree=0; tot=0
        for sid,st in enumerate(states):
            for ai,a in enumerate(tb.ACTIONS):
                nxt_o=tb.oracle_next(st,a); tgt=nxt_o if nxt_o is not None else st
                qs=pred_q16_state(st,a,disks,sid,ai); fs=pred_float_state(st,a)
                if qs==tgt: cor_q+=1
                if fs==tgt: cor_f+=1
                for d in range(disks):
                    zq=rows_maru[row_index[(disks,sid,ai,d)]][3]; zf=forward_float(tb.disk_features(st,a,d),W1f,b1f,W2f,b2f)
                    if max(range(3),key=lambda k:zq[k])==max(range(3),key=lambda k:zf[k]): pred_agree+=1
                    tot+=1
        acc[disks]={'q16_transition_acc':cor_q/len(states)/len(tb.ACTIONS),'float_transition_acc':cor_f/len(states)/len(tb.ACTIONS),'disk_pred_agreement':pred_agree/tot}
    obs['transition_acc']=acc
    checks['q16_4d_acc']=acc[4]['q16_transition_acc']>=0.99
    checks['q16_5d_acc']=acc[5]['q16_transition_acc']>=0.99
    checks['q16_float_agreement']=acc[5]['disk_pred_agreement']>=0.99
    # 5-disk OOD planning using Q16-predicted graph
    states5,sidx5=tb.get_states(5); dmat5,amat5=tb.all_pairs(5)
    rng=random.Random(8700); ood=[]
    while len(ood)<40:
        s=rng.randrange(len(states5)); gg=rng.randrange(len(states5)); d=dmat5[s][gg]
        if 12<=d<=20: ood.append((s,gg,d))
    mg={}
    for sid,st in enumerate(states5):
        edges=[]
        for ai,a in enumerate(tb.ACTIONS):
            ns=pred_q16_state(st,a,5,sid,ai)
            if ns!=st: edges.append((ai,sidx5[ns]))
        mg[sid]=edges
    succ=0; chks=0; opt=0; reasons={}
    for s,gg,d in ood:
        plan=tb.model_plan_from_graph(mg,s,gg)
        if plan is None: ok=False;c=0;r='no_model_path'
        else: ok,c,r=tb.kernel_verify_plan(states5[s],plan,states5[gg],22)
        reasons[r]=reasons.get(r,0)+1
        if ok: succ+=1; chks+=c
        opt+=d
    obs['q16_plan_success']=succ/len(ood); obs['q16_plan_checks']=chks/max(1,succ); obs['oracle_opt_mean']=opt/len(ood)
    obs['plan_reasons']=reasons
    checks['q16_plan_success']=obs['q16_plan_success']>=0.90
    checks['q16_plan_near_optimal']=obs['q16_plan_checks']<=obs['oracle_opt_mean']+1.0
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'Maru Q16 fixed-point relational shared-weight LRTM (per-disk 14->24 tanh LUT ->3 logits); weights and tanh LUT Q16; parity vs Python Q16 reference on all 4/5-disk transition disk rows; Q16 model-based BFS planning on 5-disk OOD distance 12..20',
            'tanh_lut_entries':len(lut),'q16_step':512,'test_pairs':[[str(states5[s]),str(states5[g]),d] for s,g,d in ood]}
    manifest={'version':'neurosym_v0.0088','runtime':'maru_v0.0029 Q16 CPU',
      'weights':{'path':'data/rel_transition_4disk_seed8701.json','sha256':sha(wpath)},
      'maru_data':{'path':'data/lrtm_q16_data_0088.l','sha256':sha(data_path),'bytes':data_path.stat().st_size},
      'source_sha256':sha(ROOT/'src/neurosym/lrtm_q16.l'),'bench_sha256':sha(ROOT/'tools/run_lrtm_q16_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_transfer_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'lrtm_q16_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['weights']['sha256']==sha(wpath),manifest['maru_data']['sha256']==sha(data_path),
      manifest['source_sha256']==sha(ROOT/'src/neurosym/lrtm_q16.l'),manifest['bench_sha256']==sha(ROOT/'tools/run_lrtm_q16_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0088','runtime':'maru_v0.0029 Q16 CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'lrtm_q16_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSQ16 checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSQ16 rows',len(rows),'max_diff',max_diff,'bad',bad_rows,'elapsed',obs['elapsed_s'])
    print('NSQ16 acc',acc,'plan_succ',obs['q16_plan_success'],'checks',obs['q16_plan_checks'],'opt',obs['oracle_opt_mean'])
    print('G-NS-LRTM-Q16-PARITY-0088','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
