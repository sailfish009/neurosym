#!/usr/bin/env python3
"""G-NS-DIALOGUE-LATTICE-ACTION-Q16-0106: Maru Q16 lattice + no-repeat action head."""
import hashlib, json, math, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; MARU=Path('/research/maru_v0.0029'); OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools')); sys.path.insert(0,str(ROOT/'../neurosym_v0.0100/tools')); sys.path.insert(0,str(ROOT/'../neurosym_v0.0104/tools'))
import run_lattice_reasoner_bench as base
import run_dialogue_lattice_bench as dl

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
    wpath=ROOT/'data/dialogue_seed10401.json'; awpath=ROOT/'data/action_seed10401.json'
    W=json.loads(wpath.read_text()); AW=json.loads(awpath.read_text())
    W1=[[q16(v) for v in r] for r in W['W1']]; b1=[q16(v) for v in W['b1']]
    W2=[[q16(v) for v in r] for r in W['W2']]; b2=[q16(v) for v in W['b2']]
    A1=[[q16(v) for v in r] for r in AW['W1']]; Ab1=[q16(v) for v in AW['b1']]
    A2=[[q16(v) for v in r] for r in AW['W2']]; Ab2=[q16(v) for v in AW['b2']]
    tanh,sig=make_luts()
    eps=dl.make_episodes(10403,60,6,5,7)
    def degs_q16(rules,N):
        nr=len(rules); out=[]
        for j in range(N):
            dh=sum(1 for prems,head,ar in rules if head==j)
            db=sum(1 for prems,head,ar in rules if j in prems)
            out.append(((dh*Q)//nr,(db*Q)//nr))
        return out
    def pred_q16(lo,rules,degs,j):
        mt=0
        for prems,head,ar in rules:
            if head==j:
                prod=Q
                for p in prems: prod=qmul(prod,lo[p])
                if prod>mt: mt=prod
        x=[lo[j],mt,degs[j][0],degs[j][1]]
        h=[]
        for i in range(len(W1)):
            z=b1[i]
            for k in range(4): z+=qmul(W1[i][k],x[k])
            v=max(-4*Q,min(4*Q,z)); h.append(tanh[(v+4*Q)//512])
        z=b2[0]
        for i in range(16): z+=qmul(W2[0][i],h[i])
        v=max(-8*Q,min(8*Q,z)); return sig[(v+8*Q)//1024]
    def act_score_q16(cand,N,last):
        prio=0 if cand==N else Q-((cand*Q)//N)
        x=[prio,Q if cand==N else 0,Q if cand==last else 0]
        h=[]
        for i in range(len(A1)):
            z=Ab1[i]
            for k in range(3): z+=qmul(A1[i][k],x[k])
            v=max(-4*Q,min(4*Q,z)); h.append(tanh[(v+4*Q)//512])
        z=Ab2[0]
        for i in range(10): z+=qmul(A2[0][i],h[i])
        return z
    def choose_q16(cands,N,last):
        best=-999999999; bid=cands[0]
        for c in cands:
            sc=act_score_q16(c,N,last)
            if sc>best: best=sc; bid=c
        return bid
    # Python Q16 reference
    py_rows={}
    for eid,ep in enumerate(eps):
        N=ep['N']; rules=ep['rules']; degs=degs_q16(rules,N); lo=[0]*N; last=-1
        for t,mask in enumerate(ep['turns']):
            for j in range(N):
                if (mask>>j)&1: lo[j]=Q
            for k in range(3):
                lo=[max(lo[j],pred_q16(lo,rules,degs,j)) for j in range(N)]
            am=sum(1<<j for j in range(N) if lo[j]>=Q//2)
            cands=[j for j in range(N) if (am>>j)&1]+[N]
            act=choose_q16(cands,N,last); last=act
            py_rows[(eid,t)]=(am,act)
    # Python float reference (update + action)
    def pred_f(lo,rules,defs,j):
        mt=0.0
        for prems,head,ar in rules:
            if head==j:
                prod=1.0
                for p in prems: prod*=lo[p]
                if prod>mt: mt=prod
        x=[lo[j],mt,defs[j][0],defs[j][1]]
        h=[math.tanh(sum(W['W1'][i][k]*x[k] for k in range(4))+W['b1'][i]) for i in range(16)]
        p=sum(W['W2'][0][i]*h[i] for i in range(16))+W['b2'][0]
        return 1/(1+math.exp(-p))
    def act_score_f(cand,N,last):
        prio=0.0 if cand==N else 1.0-(cand/max(1,N))
        x=[prio,1.0 if cand==N else 0.0,1.0 if cand==last else 0.0]
        h=[math.tanh(sum(AW['W1'][i][k]*x[k] for k in range(3))+AW['b1'][i]) for i in range(len(AW['W1']))]
        return sum(AW['W2'][0][i]*h[i] for i in range(len(h)))+AW['b2'][0]
    float_rows={}
    for eid,ep in enumerate(eps):
        N=ep['N']; rules=ep['rules']; nr=len(rules); lo=[0.0]*N; last=-1
        defs=[(sum(1 for prems,head,ar in rules if head==j)/nr,sum(1 for prems,head,ar in rules if j in prems)/nr) for j in range(N)]
        for t,mask in enumerate(ep['turns']):
            for j in range(N):
                if (mask>>j)&1: lo[j]=1.0
            for k in range(3):
                lo=[max(lo[j],pred_f(lo,rules,defs,j)) for j in range(N)]
            am=sum(1<<j for j in range(N) if lo[j]>=0.5)
            cands=[j for j in range(N) if (am>>j)&1]+[N]
            best=-999999; ba=cands[0]
            for c in cands:
                sc=act_score_f(c,N,last)
                if sc>best: best=sc; ba=c
            last=ba
            float_rows[(eid,t)]=(am,ba)
    # Maru runs (source files + existing weights data + episodes override + action weights data + driver)
    script=OUT/'tmp_lat_action_run_0106.l'; script.write_text('(la-run-actions)\n')
    def run_maru(outname):
        maru=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        files=[str(ROOT/'src/neurosym/lattice_q16.l'),str(ROOT/'src/neurosym/lattice_action_q16.l'),
               str(ROOT/'data/lattice_q16_data_0105.l'),str(ROOT/'data/lattice_episodes_0106.l'),
               str(ROOT/'data/lattice_action_data_0106.l'),str(script)]
        cmd=[str(MARU/'runtime/maru-socket')]+maru+files
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=240,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rc1,out1=run_maru('lat_action_q16_run1.txt'); rc2,out2=run_maru('lat_action_q16_run2.txt')
    mrows={}
    for m in re.finditer(r'@@LATQ-ROW \(latq (\d+) (\d+) (\d+) (-?\d+)\)@@',out1):
        mrows[(int(m.group(1)),int(m.group(2)))]=(int(m.group(3)),int(m.group(4)))
    obs['n_rows']=len(mrows)
    checks['maru_rc_rows']=(rc1==0 and len(mrows)==len(eps)*5)
    checks['active_parity']=(all(mrows[k][0]==py_rows[k][0] for k in py_rows))
    checks['action_parity']=(all(mrows[k][1]==py_rows[k][1] for k in py_rows))
    checks['deterministic']=(rc2==0 and out1==out2)
    # oracle active + action metrics
    cor=tot=tp=fp=def_t=amatch=atot=repeats=pairs=0
    eq_active=eq_action=0; total_bits=0
    for eid,ep in enumerate(eps):
        N=ep['N']; cum=0; last=-1
        for t,mask in enumerate(ep['turns']):
            cum|=mask
            bits=base.closure(cum,ep['rules'],N)
            tgt=sum(1<<j for j in range(N) if bits[j])
            pred,act=mrows.get((eid,t),(0,N)); fpred,fact=float_rows.get((eid,t),(0,N))
            # oracle no-repeat action over target active candidates
            oc=[j for j in range(N) if (tgt>>j)&1]+[N]
            oa=None
            for c in oc:
                if c!=last: oa=c; break
            if oa is None: oa=N
            if act==oa: amatch+=1
            atot+=1
            if last!=-1 and act==last: repeats+=1
            if last!=-1: pairs+=1
            last=act
            for j in range(N):
                pj=1 if (pred>>j)&1 else 0; tj=1 if (tgt>>j)&1 else 0
                if pj==tj: cor+=1
                tot+=1
                if tj==1: def_t+=1
                if pj==1:
                    if tj==1: tp+=1
                    else: fp+=1
            for j in range(N):
                total_bits+=1
                if ((pred>>j)&1)==((fpred>>j)&1): eq_active+=1
            if act==fact: eq_action+=1
    obs['active_acc']=cor/tot; obs['gated_verified_recall']=tp/max(1,def_t); obs['raw_unsound_rate']=fp/tot
    obs['action_oracle_match']=amatch/max(1,atot); obs['repeat_rate']=repeats/max(1,pairs)
    obs['float_active_agree']=eq_active/max(1,total_bits); obs['float_action_agree']=eq_action/max(1,atot)
    checks['active_acc']=obs['active_acc']>=0.95
    checks['gated_recall']=obs['gated_verified_recall']>=0.95
    checks['action_match']=obs['action_oracle_match']>=0.95
    checks['repeat_rate']=obs['repeat_rate']<=0.01
    checks['float_agree']=(obs['float_active_agree']>=0.95 and obs['float_action_agree']>=0.95)
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'Maru Q16 end-to-end v0104 lattice active-intent reasoner + history-conditioned action scorer (3->10 tanh->1 logit) with no-repeat candidate selection; first 60 v0104 OOD episodes (N=6,T=5,seed10403)',
            'n_episodes':len(eps),'n_rows':len(eps)*5,'update_lut_tanh':1025,'update_lut_sig':1025,'action_head':'3 features priority/is_fallback/is_last'}
    manifest={'version':'neurosym_v0.0106','runtime':'maru_v0.0029 Q16 CPU',
      'update_weights':{'path':'data/dialogue_seed10401.json','sha256':sha(wpath)},
      'action_weights':{'path':'data/action_seed10401.json','sha256':sha(awpath)},
      'episodes_data':{'path':'data/lattice_episodes_0106.l','sha256':sha(ROOT/'data/lattice_episodes_0106.l')},
      'action_q16_data':{'path':'data/lattice_action_data_0106.l','sha256':sha(ROOT/'data/lattice_action_data_0106.l')},
      'update_source_sha256':sha(ROOT/'src/neurosym/lattice_q16.l'),
      'action_source_sha256':sha(ROOT/'src/neurosym/lattice_action_q16.l'),
      'bench_sha256':sha(ROOT/'tools/run_lattice_action_q16_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'lattice_action_q16_0106_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['update_weights']['sha256']==sha(wpath),manifest['action_weights']['sha256']==sha(awpath),
      manifest['episodes_data']['sha256']==sha(ROOT/'data/lattice_episodes_0106.l'),
      manifest['action_q16_data']['sha256']==sha(ROOT/'data/lattice_action_data_0106.l'),
      manifest['update_source_sha256']==sha(ROOT/'src/neurosym/lattice_q16.l'),
      manifest['action_source_sha256']==sha(ROOT/'src/neurosym/lattice_action_q16.l'),
      manifest['bench_sha256']==sha(ROOT/'tools/run_lattice_action_q16_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0106','runtime':'maru_v0.0029 Q16 CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'lattice_action_q16_0106_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSLAQ checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSLAQ rows',len(mrows),'active_acc',round(obs['active_acc'],4),'gated',round(obs['gated_verified_recall'],4),'action_match',round(obs['action_oracle_match'],4),'repeat',round(obs['repeat_rate'],4),'float_agree',round(obs['float_active_agree'],4),round(obs['float_action_agree'],4),'elapsed',obs['elapsed_s'])
    print('G-NS-DIALOGUE-LATTICE-ACTION-Q16-0106','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
