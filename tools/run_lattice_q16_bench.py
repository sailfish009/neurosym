#!/usr/bin/env python3
"""G-NS-DIALOGUE-LATTICE-Q16-0105: Maru Q16 parity for v0104 lattice reasoner."""
import hashlib, json, math, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; MARU=Path('/research/maru_v0.0029'); OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools')); sys.path.insert(0,'/research/neurosym_v0.0100/tools')
import run_dialogue_lattice_bench as dl
import run_lattice_reasoner_bench as base

Q=65536
def q16(v): return int(round(v*Q))
def qmul(a,b):
    x=a*b
    return (x+32768)//Q if x>=0 else -((-x+32768)//Q)
def make_luts():
    tanh=[q16(math.tanh(-4+i/128)) for i in range(1025)]
    sig=[q16(1/(1+math.exp(-(-8+i/64)))) for i in range(1025)]
    return tanh,sig

def main():
    t0=time.time(); checks={}; obs={}
    wpath=ROOT/'data/dialogue_seed10401.json'
    W=json.loads(wpath.read_text())
    W1=[[q16(v) for v in r] for r in W['W1']]; b1=[q16(v) for v in W['b1']]
    W2=[[q16(v) for v in r] for r in W['W2']]; b2=[q16(v) for v in W['b2']]
    tanh,sig=make_luts()
    eps=dl.make_episodes(10403,30,6,5,7)
    # Python Q16 reference
    def pred_q16(lo,rules,degs,j):
        mt=0
        for prems,head,ar in rules:
            if head==j:
                prod=Q
                for p in prems: prod=qmul(prod,lo[p])
                if prod>mt: mt=prod
        x=[lo[j],mt,degs[j][0],degs[j][1]]
        raw=[]
        for i in range(len(W1)):
            s=b1[i]
            for k in range(len(x)): s+=qmul(W1[i][k],x[k])
            v=max(-4*Q,min(4*Q,s)); h=tanh[(v+4*Q)//512]; raw.append(h)
        z=b2[0]
        for i in range(len(raw)): z+=qmul(W2[0][i],raw[i])
        v=max(-8*Q,min(8*Q,z)); return sig[(v+8*Q)//1024]
    def degs_q16(rules,N):
        nr=len(rules); out=[]
        for j in range(N):
            dh=sum(1 for prems,head,ar in rules if head==j)
            db=sum(1 for prems,head,ar in rules if j in prems)
            out.append(((dh*Q)//nr,(db*Q)//nr))
        return out
    def q16_masks():
        masks={}; mono_viol=0
        for eid,ep in enumerate(eps):
            N=ep['N']; rules=ep['rules']; degs=degs_q16(rules,N); lo=[0]*N
            for t,mask in enumerate(ep['turns']):
                for j in range(N):
                    if (mask>>j)&1: lo[j]=Q
                for k in range(3):
                    nlo=[]
                    for j in range(N):
                        p=pred_q16(lo,rules,degs,j)
                        v=max(lo[j],p)
                        if v<lo[j]: mono_viol+=1
                        nlo.append(v)
                    lo=nlo
                am=sum(1<<j for j in range(N) if lo[j]>=Q//2)
                masks[(eid,t)]=am
        return masks,mono_viol
    py_masks,mono=q16_masks()
    # Python float reference (loaded weights)
    def pred_f(lo,rules,degs,j):
        mt=0.0
        for prems,head,ar in rules:
            if head==j:
                prod=1.0
                for p in prems: prod*=lo[p]
                if prod>mt: mt=prod
        x=[lo[j],mt,degs[j][0],degs[j][1]]
        h=[math.tanh(sum(W['W1'][i][k]*x[k] for k in range(4))+W['b1'][i]) for i in range(16)]
        z=sum(W['W2'][0][i]*h[i] for i in range(16))+W['b2'][0]
        return 1/(1+math.exp(-z))
    float_masks={}
    for eid,ep in enumerate(eps):
        N=ep['N']; rules=ep['rules']; nr=len(rules); lo=[0.0]*N
        defs=[(sum(1 for prems,head,ar in rules if head==j)/nr,sum(1 for prems,head,ar in rules if j in prems)/nr) for j in range(N)]
        for t,mask in enumerate(ep['turns']):
            for j in range(N):
                if (mask>>j)&1: lo[j]=1.0
            for k in range(3):
                nlo=[]
                for j in range(N):
                    p=pred_f(lo,rules,defs,j); nlo.append(max(lo[j],p))
                lo=nlo
            float_masks[(eid,t)]=sum(1<<j for j in range(N) if lo[j]>=0.5)
    # Maru runs
    script=OUT/'tmp_lat_run_0105.l'; script.write_text('(la-run)\n')
    def run_maru(outname):
        maru=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+maru+[str(ROOT/'src/neurosym/lattice_q16.l'),str(ROOT/'data/lattice_q16_data_0105.l'),str(script)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rc1,out1=run_maru('lat_q16_run1.txt'); rc2,out2=run_maru('lat_q16_run2.txt')
    mrows={}
    for m in re.finditer(r'@@LAT-ROW \(lat (\d+) (\d+) (\d+)\)@@',out1):
        mrows[(int(m.group(1)),int(m.group(2)))]=int(m.group(3))
    obs['n_rows']=len(mrows)
    checks['maru_rc_rows']=(rc1==0 and len(mrows)==len(eps)*5)
    checks['q16_parity']=(mrows==py_masks)
    checks['deterministic']=(rc2==0 and out1==out2)
    checks['monotone_zero']=mono==0
    # oracle targets and metrics
    cor=tot=tp=fp=def_t=0; eq_float=bits=0
    for eid,ep in enumerate(eps):
        N=ep['N']; cum=0
        for t,mask in enumerate(ep['turns']):
            cum|=mask
            bits_t=base.closure(cum,ep['rules'],N)
            tgt=sum(1<<j for j in range(N) if bits_t[j])
            pred=mrows.get((eid,t),0); fpred=float_masks.get((eid,t),0)
            for j in range(N):
                pj=1 if (pred>>j)&1 else 0; tj=1 if (tgt>>j)&1 else 0
                if pj==tj: cor+=1
                tot+=1
                if tj==1: def_t+=1
                if pj==1:
                    if tj==1: tp+=1
                    else: fp+=1
            for j in range(N):
                bits+=1
                if ((pred>>j)&1)==((fpred>>j)&1): eq_float+=1
    obs['q16_active_acc']=cor/tot; obs['q16_gated_verified_recall']=tp/max(1,def_t)
    obs['q16_raw_unsound_rate']=fp/tot; obs['q16_float_agreement']=eq_float/bits
    checks['q16_active_acc']=obs['q16_active_acc']>=0.95
    checks['q16_gated_recall']=obs['q16_gated_verified_recall']>=0.95
    checks['q16_float_agree']=obs['q16_float_agreement']>=0.95
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'Maru Q16 v0104 lattice reasoner: Q16 features/MLP (4->16 tanh LUT->1 sigmoid LUT), monotone join lo=max(lo,p), 3 loops/turn; first 30 v0104 test episodes (N=6,T=5,150 rows)',
            'test_seed':10403,'n_episodes':len(eps),'n_rows':len(eps)*5,'tanh_lut':1025,'sig_lut':1025}
    manifest={'version':'neurosym_v0.0105','runtime':'maru_v0.0029 Q16 CPU',
      'weights':{'path':'data/dialogue_seed10401.json','sha256':sha(wpath)},
      'data':{'path':'data/lattice_q16_data_0105.l','sha256':sha(ROOT/'data/lattice_q16_data_0105.l')},
      'source_sha256':sha(ROOT/'src/neurosym/lattice_q16.l'),
      'bench_sha256':sha(ROOT/'tools/run_lattice_q16_bench.py'),
      'base_source_sha256':sha(Path('/research/neurosym_v0.0104/tools/run_dialogue_lattice_bench.py')),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'lattice_q16_0105_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['weights']['sha256']==sha(wpath),manifest['data']['sha256']==sha(ROOT/'data/lattice_q16_data_0105.l'),
      manifest['source_sha256']==sha(ROOT/'src/neurosym/lattice_q16.l'),manifest['bench_sha256']==sha(ROOT/'tools/run_lattice_q16_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0105','runtime':'maru_v0.0029 Q16 CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'lattice_q16_0105_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSLQ16 checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSLQ16 rows',len(mrows),'acc',round(obs['q16_active_acc'],4),'gated',round(obs['q16_gated_verified_recall'],4),'float_agree',round(obs['q16_float_agreement'],4),'unsound',obs['q16_raw_unsound_rate'],'elapsed',obs['elapsed_s'])
    print('G-NS-DIALOGUE-LATTICE-Q16-0105','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
