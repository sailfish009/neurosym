#!/usr/bin/env python3
"""G-NS-BARA-Q16-PARITY-0078: Maru Q16 inference parity for BARA."""
import hashlib, json, math, os, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
sys.path.insert(0,str(ROOT/'tools'))
import run_bara_attention_bench as base
import run_bara_binding_bench as bind

Q=65536
def bq_idiv(a,b):
    return int(a/b)  # Maru / truncates toward zero; callers use small ints
def bq_idiv_exact(a,b):
    if b==0: return 0
    q=abs(a)//abs(b)
    return q if (a>=0)==(b>=0) else -q
def bq_mul(a,b):
    x=a*b
    if x>=0: return (x+32768)//65536
    return -((-x+32768)//65536)
def q16(x): return int(round(x*65536))
def matvec(W,x):
    return [sum(bq_mul(W[i][j],x[j]) for j in range(len(x))) for i in range(len(W))]
def dot(a,b):
    return sum(bq_mul(x,y) for x,y in zip(a,b))
def make_lut():
    return [int(round(math.exp(-i/16.0)*65536)) for i in range(1024)]
def ref_forward(ids,mask,E,Wq,Wk,Wv,wout,bias,scale,lut):
    D=len(wout)
    X=[E[i][:] for i in ids]
    Qs=[matvec(Wq,x) for x in X]; Ks=[matvec(Wk,x) for x in X]; Vs=[matvec(Wv,x) for x in X]
    N=len(ids); Hs=[]
    for i in range(N):
        allowed=[j for j in range(N) if j in mask[i]]
        scores=[]
        for j in allowed:
            sc=bq_mul(dot(Qs[i],Ks[j]),scale)
            scores.append((j,sc))
        mx=max(s for _,s in scores)
        ws=[]
        for j,sc in scores:
            diff=mx-sc; idx=min(1023,diff//4096)
            ws.append((j,lut[idx]))
        sm=sum(w for _,w in ws)
        C=[0]*D
        for j,w in ws:
            aj=bq_idiv_exact(w*65536,sm)
            for d in range(D): C[d]+=bq_mul(aj,Vs[j][d])
        Hs.append([X[i][d]+C[d] for d in range(D)])
    pool=[bq_idiv_exact(sum(H[d] for H in Hs),N) for d in range(D)]
    return dot(wout,pool)+bias

def fmt_list(xs): return '(list '+' '.join(str(x) for x in xs)+')'
def fmt_nested(mat): return '(list '+' '.join(fmt_list(r) for r in mat)+')'

def main():
    checks={}; obs={}
    # deterministic v0.0077 train/test same seeds
    train=[bind.gen_binding_group(random.Random(7701+i)) for i in range(100)]
    test=[bind.gen_binding_group(random.Random(7801+i)) for i in range(30)]
    vocab=bind.make_vocab(train)
    Bt=bind.prep_bind(train,vocab,'bara'); Bi=bind.prep_bind(test,vocab,'bara')
    t0=time.time(); model=base.train_model(Bt,dim=8,epochs=30,lr=0.025,seed=7701,vocab_size=len(vocab)); train_s=round(time.time()-t0,2)
    float_eval=bind.eval_bind(model,Bi)
    # quantize
    E=[[q16(v) for v in row] for row in model.E]
    Wq=[[q16(v) for v in row] for row in model.Wq]
    Wk=[[q16(v) for v in row] for row in model.Wk]
    Wv=[[q16(v) for v in row] for row in model.Wv]
    wout=[q16(v) for v in model.wout]; bias=q16(model.b)
    scale=q16(1.0/math.sqrt(8))
    lut=make_lut()
    # samples data
    samples_l=[]; ref_scores={}; sid=0
    for gid,item in enumerate(Bi):
        for cid,sm in enumerate(item['samps']):
            ids=sm['ids']; mask=sm['mask']
            allowed=[[j for j in range(len(mask[i])) if mask[i][j]] for i in range(len(mask))]
            ref=ref_forward(ids,allowed,E,Wq,Wk,Wv,wout,bias,scale,lut)
            ref_scores[(gid,cid)]=ref
            samples_l.append((sid,gid,cid,ids,allowed)); sid+=1
    # write Maru data file
    lines=['(define BARA-D 8)',
      '(define BARA-SCALE '+str(scale)+')',
      '(define BARA-EXP (list '+' '.join(str(x) for x in lut)+'))',
      '(define BARA-E (list '+' '.join(fmt_list(r) for r in E)+'))',
      '(define BARA-WQ (list '+' '.join(fmt_list(r) for r in Wq)+'))',
      '(define BARA-WK (list '+' '.join(fmt_list(r) for r in Wk)+'))',
      '(define BARA-WV (list '+' '.join(fmt_list(r) for r in Wv)+'))',
      '(define BARA-WOUT '+fmt_list(wout)+')',
      '(define BARA-B '+str(bias)+')',
      '(define BARA-SAMPLES (list']
    for sid,gid,cid,ids,allowed in samples_l:
        mask_s='(list '+' '.join(fmt_list(r) for r in allowed)+')'
        lines.append('  (list '+str(sid)+' '+str(gid)+' '+str(cid)+' '+fmt_list(ids)+' '+mask_s+')')
    lines.append('))')
    data_path=ROOT/'data/bara_q16_data_0078.l'; data_path.write_text('\n'.join(lines)+'\n')
    script=ROOT/'out/tmp_bara_q16_run.l'; script.write_text('(bq-run)\n')
    def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    # run Maru twice for deterministic
    def run_maru(outname):
        maru_files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+maru_files+[str(ROOT/'src/neurosym/bara_q16.l'),str(data_path),str(script)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
        (OUT/outname).write_text((p.stdout or '')+(p.stderr or ''))
        return p.returncode,(p.stdout or '')+(p.stderr or '')
    rc1,out1=run_maru('bara_q16_run1.txt'); rc2,out2=run_maru('bara_q16_run2.txt')
    def parse_rows(out):
        rows={}
        for m in re.finditer(r'@@BARA-ROW \(bara sid (\d+) gid (\d+) cid (\d+) score (-?\d+)\)@@',out):
            rows[(int(m.group(2)),int(m.group(3)))]=int(m.group(4))
        return rows
    rows1=parse_rows(out1); rows2=parse_rows(out2)
    checks['maru_rc0']=rc1==0 and rc2==0 and len(rows1)==len(samples_l) and rows1==rows2
    checks['all_rows']=len(rows1)==240
    diffs=[abs(rows1[k]-ref_scores[k]) for k in ref_scores if k in rows1]
    max_diff=max(diffs) if diffs else 999999
    obs['rows']=len(rows1); obs['max_abs_diff']=max_diff; obs['float_eval']=float_eval; obs['train_s']=train_s
    checks['q16_ref_exact']=bool(len(diffs)==len(ref_scores) and max_diff==0)
    # group top1 from Maru Q16 vs float model
    maru_top=[]; float_top=[]
    for gid,item in enumerate(Bi):
        g=item['group']
        scm=[rows1.get((gid,cid),-10**18) for cid in range(len(item['samps']))]
        om=sorted(range(len(scm)),key=lambda i:(-scm[i],i))[0]
        maru_top.append(om)
        # float score from model
        fs=[]
        for sm in item['samps']:
            s,_=model.forward_one(sm['ids'],sm['mask']); fs.append(s)
        of=sorted(range(len(fs)),key=lambda i:(-fs[i],i))[0]
        float_top.append(of)
    m_top1=sum(1 for gid,om in enumerate(maru_top) if om==Bi[gid]['group']['pos'])
    f_top1=sum(1 for gid,of in enumerate(float_top) if of==Bi[gid]['group']['pos'])
    parity=sum(1 for a,b in zip(maru_top,float_top) if a==b)
    sound=sum(1 for gid,om in enumerate(maru_top) if bind.admissible_bind(Bi[gid]['group'],Bi[gid]['group']['cands'][om]))
    obs['maru_q16_top1']=m_top1; obs['float_top1']=f_top1; obs['top1_parity']=parity; obs['sound']=sound
    checks['maru_top1_strong']=m_top1>=26  # >=0.85
    checks['maru_sound']=sound==30
    checks['float_strong']=f_top1>=26
    checks['top1_parity_strong']=parity>=27
    # manifest
    manifest={'version':'neurosym_v0.0078','runtime':'maru_v0.0029 Q16 CPU',
      'weights':{'path':'data/bara_q16_data_0078.l','sha256':sha_file(data_path),'bytes':data_path.stat().st_size,
                 'weight_hash':sha_obj({'E':E,'Wq':Wq,'Wk':Wk,'Wv':Wv,'wout':wout,'b':bias,'scale':scale})},
      'source_sha256':sha_file(ROOT/'src/neurosym/bara_q16.l'),
      'training_source_sha256':sha_file(ROOT/'tools/run_bara_binding_bench.py'),
      'lut_sha256':sha_obj(lut),'samples':len(samples_l)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'bara_q16_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=bool(manifest['weights']['sha256']==sha_file(data_path) and manifest['source_sha256']==sha_file(ROOT/'src/neurosym/bara_q16.l') and manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}))
    ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0078','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'bara_q16_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSBQ16 checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSBQ16 obs',obs)
    print('G-NS-BARA-Q16-PARITY-0078','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
