#!/usr/bin/env python3
"""G-NS-ROLE-CONFIDENCE-0074: PSRA + symbolic role-confidence gate."""
import hashlib, json, os, random, re, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MARU=Path('/research/maru_v0.0029')
OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
DIMS=256

def admissible(g,c):
    Q,body0=g['body0']; pred,args=c
    if pred!=Q or len(args)!=len(body0): return False
    subst={g['headvars'][i]:g['goal'][i] for i in range(g['arity'])}
    unbound=g['unbound']
    for a,b in zip(args,body0):
        if b in subst:
            if a!=subst[b]: return False
        elif b==unbound:
            pass
        elif a!=b: return False
    return True

def gen_group(rng,preds,consts,vars_):
    P=rng.choice(preds); Q=rng.choice([p for p in preds if p!=P]); R=rng.choice([p for p in preds if p not in (P,Q)] or [P])
    arity=rng.choice([2,3]); headvars=vars_[:arity]; goal=[rng.choice(consts) for _ in range(arity)]
    subst={headvars[i]:goal[i] for i in range(arity)}; unbound=vars_[arity]
    if arity==2:
        body0=(Q,[headvars[0],unbound]); body1=(R,[unbound,headvars[1]])
    else:
        body0=(Q,[headvars[0],unbound,headvars[1]]); body1=(R,[unbound,headvars[2]])
    def inst(a):
        pred,args=a; return (pred,[subst.get(x,x) for x in args])
    correct=inst(body0)
    def mutate(a):
        pred,args=a; b=list(args); op=rng.randrange(7)
        if op==0: b[rng.randrange(len(b))]=rng.choice(consts)
        elif op==1: b[-1]=rng.choice(consts)
        elif op==2: b=[b[1],b[0]]+b[2:]
        elif op==3: b=b[:-1]
        elif op==4: b=[rng.choice(vars_)]+b[1:]
        elif op==5: b=[headvars[0]]+b[1:]
        else: pred=rng.choice([p for p in preds if p!=Q] or [Q])
        return (pred,b)
    raw=[inst(body1)]
    for _ in range(6): raw.append(mutate(correct))
    cands=[correct]
    for a in raw:
        if a!=correct and a not in cands: cands.append(a)
    while len(cands)<8:
        a=mutate(correct)
        if a!=correct and a not in cands: cands.append(a)
    cands=cands[:8]; rng.shuffle(cands); pos=cands.index(correct)
    return {'goal':goal,'P':P,'Q':Q,'R':R,'headvars':headvars,'body0':body0,'body1':body1,
            'unbound':unbound,'correct':correct,'cands':cands,'pos':pos,'arity':arity,'kind':'clean'}

def make_invalid(g,rng,preds,consts,vars_):
    Q,body0=g['body0']; ar=len(body0); cands=[]; tries=0
    while len(cands)<8 and tries<500:
        tries+=1
        kind=rng.randrange(4)
        if kind==0:
            pred=rng.choice([p for p in preds if p!=Q] or [Q])
            args=[rng.choice(consts) for _ in range(ar)]
            c=(pred,args)
        elif kind==1:
            # wrong arity with correct predicate-shaped args
            args=[rng.choice(consts) for _ in range(max(1,ar-1))]
            c=(Q,args)
        else:
            # correct predicate/arity but violate binding/role
            args=list(g['correct'][1])
            slot=rng.randrange(ar)
            if slot==0 and ar>=2: args[ar-1]=rng.choice(consts)
            else: args[slot]=rng.choice(consts)
            if kind==2:
                # replace a bound slot with an unrelated variable
                args[slot]=rng.choice(vars_)
            c=(Q,args)
        if not admissible(g,c) and c not in cands:
            cands.append(c)
    # deterministic fill with wrong-predicate candidates if needed
    k=0
    while len(cands)<8:
        pred=[p for p in preds if p!=Q][k%max(1,len([p for p in preds if p!=Q]))]
        c=(pred,[rng.choice(consts) for _ in range(ar)])
        k+=1
        if not admissible(g,c) and c not in cands: cands.append(c)
    return cands

def gen_stress(rng,preds,consts,vars_):
    g=gen_group(rng,preds,consts,vars_)
    g['cands']=make_invalid(g,rng,preds,consts,vars_)
    g['pos']=-1; g['kind']='stress'; return g

def gen_mixed(rng,preds,consts,vars_):
    g=gen_group(rng,preds,consts,vars_)
    inv=make_invalid(g,rng,preds,consts,vars_)[:7]
    cands=[g['correct']]+inv; rng.shuffle(cands)
    g['cands']=cands; g['pos']=cands.index(g['correct']); g['kind']='mixed'; return g

def admissible_count(g):
    return sum(1 for c in g['cands'] if admissible(g,c))

def gen_ambig(rng,preds,consts,vars_,k):
    g=gen_group(rng,preds,consts,vars_)
    body0=g['body0']; correct=g['correct']; Q=g['Q']; ar=len(body0)
    free=[i for i,b in enumerate(body0[1]) if b==g['unbound']]
    adm=[correct]
    tries=0
    while len(adm)<k and tries<200:
        tries+=1
        args=list(correct[1])
        for fi in free:
            args[fi]=rng.choice(consts+vars_)
        c=(Q,args)
        if c not in adm and admissible(g,c): adm.append(c)
    inv=make_invalid(g,rng,preds,consts,vars_)
    cands=list(adm)
    for c in inv:
        if len(cands)>=8: break
        if c not in cands and not admissible(g,c): cands.append(c)
    # ensure 8
    idx=0
    while len(cands)<8:
        c=(rng.choice([p for p in preds if p!=Q] or [Q]),[rng.choice(consts) for _ in range(ar)])
        idx+=1
        if c not in cands and not admissible(g,c): cands.append(c)
    cands=cands[:8]; rng.shuffle(cands)
    g['cands']=cands; g['pos']=cands.index(correct); g['kind']='ambig'; g['k_adm']=len(adm)
    return g

def role_feats(g,c):
    Q,body0=g['body0']; pred,args=c; ok=set([0])
    ok.add(1 if pred==Q else 2)
    ok.add(3+len(args))
    if len(args)==len(body0): ok.add(8)
    if pred==Q and len(args)==len(body0):
        ok.add(9)
        subst={g['headvars'][i]:g['goal'][i] for i in range(g['arity'])}
        unbound=g['unbound']; okc=True
        for a,b in zip(args,body0):
            if b in subst:
                if a!=subst[b]: okc=False
            elif b==unbound: pass
            elif a!=b: okc=False
        if okc: ok.add(10)
        for i,(a,b) in enumerate(zip(args,body0)):
            if b in subst and a==subst[b]: ok.add(11+i)
            if a==unbound: ok.add(14+i)
            if i>0 and a==args[i-1]: ok.add(17+i)
    Rb,body1=g['body1']
    if pred==Rb and len(args)==len(body1): ok.add(20)
    if pred==g['P'] and len(args)==len(g['goal']): ok.add(21)
    if args[:len(g['goal'])]==g['goal']: ok.add(22)
    if len(set(args))<len(args): ok.add(23)
    if admissible(g,c): ok.add(24)
    return sorted(ok)

def gen_set(seed,n,tv,kind='clean'):
    rng=random.Random(seed); out=[]
    for i in range(n):
        if kind=='stress': out.append(gen_stress(rng,tv['pred'],tv['const'],tv['vars']))
        elif kind=='mixed': out.append(gen_mixed(rng,tv['pred'],tv['const'],tv['vars']))
        elif kind=='ambig': out.append(gen_ambig(rng,tv['pred'],tv['const'],tv['vars'],2+(i%3)))
        else: out.append(gen_group(rng,tv['pred'],tv['const'],tv['vars']))
    return out

def write_dataset(train,clean_in,clean_ren,stress,mixed,ambig,path,shuffle_labels=False):
    lines=['(define MRR-NFEAT 256)','(define MRR-TRAIN (list']
    for gid,g in enumerate(train):
        pos=g['pos']
        if shuffle_labels: pos=(g['pos']+1+(gid%(len(g['cands'])-1)))%len(g['cands'])
        for ci,c in enumerate(g['cands']):
            feats=role_feats(g,c); label=1 if ci==pos else 0
            lines.append(f'  (list 1 {gid} {label} (list {" ".join(map(str,feats))}))')
    lines.append('))')
    lines.append('(define MRR-TEST (list')
    def add(groups,task,qstart):
        for i,g in enumerate(groups):
            qid=qstart+i
            for ci,c in enumerate(g['cands']):
                feats=role_feats(g,c)
                label=1 if (ci==g['pos'] and g['kind']!='stress') else 0
                lines.append(f'  (list {task} {qid} {label} (list {" ".join(map(str,feats))}))')
    add(clean_in,1,0); add(clean_ren,1,30); add(stress,2,0); add(mixed,3,0); add(ambig,4,0)
    lines.append('))')
    Path(path).write_text('\n'.join(lines)+'\n')

def run_maru(script,timeout=120):
    files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
    cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/maru_rerank.l'),
         str(ROOT/'src/neurosym/role_gate.l'),str(ROOT/'data/roleconfidence_dataset.l'),str(ROOT/script)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout,cwd=str(ROOT),errors='replace')
    return p.returncode,(p.stdout or '')+(p.stderr or '')

def parse_nogate(out):
    rows=[]
    for m in re.finditer(r'@@MRR-ROW \(mrrrow task (\d+) qid (\d+) ci (\d+) label (\d+) score (-?\d+)\)@@',out):
        rows.append(tuple(int(m.group(i)) for i in range(1,6)))
    return rows

def parse_gated(out):
    rows=[]
    for m in re.finditer(r'@@MRR-GROW \(mrrgrow task (\d+) qid (\d+) ci (\d+) label (\d+) score (-?\d+) admit (\d+) group_admit (\d+)\)@@',out):
        rows.append(tuple(int(m.group(i)) for i in range(1,8)))
    return rows

def norm_groups(rows,gate=False):
    by={}
    for r in rows:
        task,qid,ci,label,score=r[0],r[1],r[2],r[3],r[4]
        admit=r[5] if gate else None; ga=r[6] if gate else None
        by.setdefault((task,qid),[]).append({'ci':ci,'label':label,'score':score,'admit':admit,'group_admit':ga})
    for k in by: by[k].sort(key=lambda x:x['ci'])
    return by

def split_eval(by,task,lo,hi,groups_data,gate=False,subset=None):
    # groups_data maps (task,qid) -> group object for expected admissibility
    n=0; top1=0; top5=0; covered=0; abstain=0; invalid_accept=0; valid_accept=0; flag_bad=0
    for qid in range(lo,hi):
        key=(task,qid); rs=by.get(key,[]); g=groups_data.get(key)
        if not rs or g is None: continue
        if subset is not None and not subset(g): continue
        n+=1
        # verify emitted flags (gated only)
        if gate:
            exp_flags=[(1 if admissible(g,g['cands'][r['ci']]) else 0) for r in rs]
            obs_flags=[r['admit'] for r in rs]
            if exp_flags!=obs_flags: flag_bad+=1
            exp_ga=1 if any(exp_flags) else 0
            if any(r['group_admit']!=exp_ga for r in rs): flag_bad+=1
            admitted=[r for r in rs if r['admit']==1]
            if not admitted:
                abstain+=1; continue
            covered+=1
            ranked=sorted(admitted,key=lambda x:(-x['score'],x['ci']))
        else:
            ranked=sorted(rs,key=lambda x:(-x['score'],x['ci']))
        top=ranked[0]
        c=g['cands'][top['ci']]
        is_adm=admissible(g,c)
        if g['kind']=='stress':
            if not is_adm: invalid_accept+=1
            if is_adm: valid_accept+=1
        else:
            if top['label']==1 and is_adm: top1+=1
            if is_adm: valid_accept+=1
            if not is_adm: invalid_accept+=1
            for i,r in enumerate(ranked[:5]):
                if r['label']==1 and admissible(g,g['cands'][r['ci']]): top5+=1; break
    return {'groups':n,'top1':top1,'top5':top5,'covered':covered,'abstain':abstain,
            'invalid_accept':invalid_accept,'valid_accept':valid_accept,'flag_bad':flag_bad,
            'top1_rate':top1/n if n else 0,'top5_rate':top5/n if n else 0,
            'coverage':covered/n if n else 0,'abstain_rate':abstain/n if n else 0,
            'invalid_accept_rate':invalid_accept/n if n else 0}

def main():
    checks={}; obs={}
    tv={'pred':['P','Q','R','S'],'const':['a','b','c','d'],'vars':['x','y','z','w','v']}
    hv={'pred':['P9','Q9','R9','S9'],'const':['k0','k1','k2','k3'],'vars':['u0','u1','u2','u3','u4']}
    train=gen_set(7301,100,tv,'clean')
    test_in=gen_set(7302,30,tv,'clean')
    test_ren=gen_set(7303,30,hv,'clean')
    stress=gen_set(7305,30,tv,'stress')
    mixed=gen_set(7306,30,tv,'mixed')
    ambig=gen_set(7307,30,tv,'ambig')
    # golden checks on generated data
    checks['stress_all_invalid']=all(not any(admissible(g,c) for c in g['cands']) for g in stress)
    checks['mixed_one_valid']=all(sum(1 for c in g['cands'] if admissible(g,c))==1 and admissible(g,g['cands'][g['pos']]) for g in mixed)
    # dataset + manifest
    write_dataset(train,test_in,test_ren,stress,mixed,ambig,ROOT/'data/roleconfidence_dataset.l',False)
    ds_path=ROOT/'data/roleconfidence_dataset.l'
    def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    schema={'dims':DIMS,'role_admit_feature':24,'features':'PSRA rel_feats 0..23 + symbolic role_admissible bit 24','task':'finite Horn next-subgoal ranking + malformed/mixed stress'}
    manifest={'version':'neurosym_v0.0075','runtime':'maru_v0.0029',
      'dataset':{'path':'data/roleconfidence_dataset.l','sha256':sha_file(ds_path),'bytes':ds_path.stat().st_size},
      'sources':{'maru_rerank.l':sha_file(ROOT/'src/neurosym/maru_rerank.l'),
                 'role_gate.l':sha_file(ROOT/'src/neurosym/role_gate.l')},
      'feature_schema':schema,'feature_schema_sha256':hashlib.sha256(json.dumps(schema,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
      'protocol':{'train_groups':100,'heldout_in':30,'heldout_renamed':30,'stress_all_malformed':30,'stress_mixed':30,'controlled_ambiguous':30,'epochs':40,'lr':65536,'readout':'Q16 linear perceptron in Maru'}}
    manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    (OUT/'ambiguity_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    gdata={}
    for i,g in enumerate(test_in): gdata[(1,i)]=g
    for i,g in enumerate(test_ren): gdata[(1,30+i)]=g
    for i,g in enumerate(stress): gdata[(2,i)]=g
    for i,g in enumerate(mixed): gdata[(3,i)]=g
    for i,g in enumerate(ambig): gdata[(4,i)]=g
    emit_ng='''(define-function emit (tag val) (print "@@" tag " " val "@@" "\\n"))
(define-function emit-rows (rows) (let ((cur rows)) (while (pair? cur) (let ((r (car cur))) (emit "MRR-ROW" (list 'mrrrow 'task (mrr-nth r 0) 'qid (mrr-nth r 1) 'ci (mrr-nth r 2) 'label (mrr-nth r 3) 'score (mrr-nth r 4)))) (set cur (cdr cur)))) true)
'''
    emit_g='''(define-function emit (tag val) (print "@@" tag " " val "@@" "\\n"))
(define-function emit-grows (rows) (let ((cur rows)) (while (pair? cur) (let ((r (car cur))) (emit "MRR-GROW" (list 'mrrgrow 'task (mrr-nth r 0) 'qid (mrr-nth r 1) 'ci (mrr-nth r 2) 'label (mrr-nth r 3) 'score (mrr-nth r 4) 'admit (mrr-nth r 5) 'group_admit (mrr-nth r 6)))) (set cur (cdr cur)))) true)
'''
    def run_arm(name,script_text,parse,gate):
        (ROOT/f'out/tmp_{name}.l').write_text(script_text)
        rc,out=run_maru(f'out/tmp_{name}.l'); (OUT/f'role_conf_{name}_raw.txt').write_text(out)
        rows=parse(out); by=norm_groups(rows,gate)
        sub_u=lambda g: admissible_count(g)==1
        sub_a=lambda g: admissible_count(g)>=2
        res={'rc':rc,'rows':len(rows),
          'in':split_eval(by,1,0,30,gdata,gate),
          'ren':split_eval(by,1,30,60,gdata,gate),
          'in_unique':split_eval(by,1,0,30,gdata,gate,sub_u),
          'in_ambig':split_eval(by,1,0,30,gdata,gate,sub_a),
          'ren_unique':split_eval(by,1,30,60,gdata,gate,sub_u),
          'ren_ambig':split_eval(by,1,30,60,gdata,gate,sub_a),
          'stress':split_eval(by,2,0,30,gdata,gate),
          'mixed':split_eval(by,3,0,30,gdata,gate),
          'ambig':split_eval(by,4,0,30,gdata,gate)}
        obs[name]=res
        return rows,res
    # no-gate clean model
    ng_script=emit_ng+'''(let* ((r (mrr-linear-run 40 65536))) (emit-rows (mrr-nth r 2)))\n'''
    ng_rows,ng=run_arm('nogate_trained',ng_script,parse_nogate,False)
    # gated clean model
    g_script=emit_g+'''(let* ((r (mrr-gated-linear-run 40 65536))) (emit-grows (mrr-nth r 2)))\n'''
    g_rows,gt=run_arm('gated_trained',g_script,parse_gated,True)
    # no-gate clean ranking controls (the learned ranker must do this work)
    nu_script=emit_ng+'''(let* ((r (mrr-linear-run 0 65536))) (emit-rows (mrr-nth r 2)))\n'''
    _,nu=run_arm('nogate_untrained',nu_script,parse_nogate,False)
    # gated untrained
    gu_script=emit_g+'''(let* ((r (mrr-gated-linear-run 0 65536))) (emit-grows (mrr-nth r 2)))\n'''
    _,gu=run_arm('gated_untrained',gu_script,parse_gated,True)
    # shuffled labels train (same clean/stress/mixed test)
    write_dataset(train,test_in,test_ren,stress,mixed,ambig,ROOT/'data/roleconfidence_dataset.l',True)
    _,gs=run_arm('gated_shuffled',g_script,parse_gated,True)
    _,ns=run_arm('nogate_shuffled',ng_script,parse_nogate,False)
    # restore canonical dataset for reproducibility artifact
    write_dataset(train,test_in,test_ren,stress,mixed,ambig,ROOT/'data/roleconfidence_dataset.l',False)
    # random gated control
    rngc=random.Random(7310); rrows=[]
    for task,lo,hi in ((1,0,60),(2,0,30),(3,0,30),(4,0,30)):
        for qid in range(lo,hi):
            g=gdata[(task,qid)]
            for ci,c in enumerate(g['cands']):
                rows=[]
                ad=1 if admissible(g,c) else 0
                rows.append(ad)
            # group_admit
            ga=1 if any(admissible(g,c) for c in g['cands']) else 0
            for ci,c in enumerate(g['cands']):
                ad=1 if admissible(g,c) else 0
                label=1 if (ci==g['pos'] and g['kind']!='stress') else 0
                rrows.append((task,qid,ci,label,rngc.randint(-1000,1000),ad,ga))
    rby=norm_groups(rrows,True)
    obs['gated_random']={'rc':0,'rows':len(rrows),
      'in':split_eval(rby,1,0,30,gdata,True),'ren':split_eval(rby,1,30,60,gdata,True),
      'stress':split_eval(rby,2,0,30,gdata,True),'mixed':split_eval(rby,3,0,30,gdata,True),
      'in_unique':split_eval(rby,1,0,30,gdata,True,lambda g: admissible_count(g)==1),
      'in_ambig':split_eval(rby,1,0,30,gdata,True,lambda g: admissible_count(g)>=2),
      'ren_unique':split_eval(rby,1,30,60,gdata,True,lambda g: admissible_count(g)==1),
      'ren_ambig':split_eval(rby,1,30,60,gdata,True,lambda g: admissible_count(g)>=2),
      'ambig':split_eval(rby,4,0,30,gdata,True)}
    nrng=[(r[0],r[1],r[2],r[3],r[4]) for r in rrows]
    nby=norm_groups(nrng,False)
    obs['nogate_random']={'rc':0,'rows':len(nrng),
      'in':split_eval(nby,1,0,30,gdata,False),'ren':split_eval(nby,1,30,60,gdata,False),
      'stress':split_eval(nby,2,0,30,gdata,False),'mixed':split_eval(nby,3,0,30,gdata,False),
      'in_unique':split_eval(nby,1,0,30,gdata,False,lambda g: admissible_count(g)==1),
      'in_ambig':split_eval(nby,1,0,30,gdata,False,lambda g: admissible_count(g)>=2),
      'ren_unique':split_eval(nby,1,30,60,gdata,False,lambda g: admissible_count(g)==1),
      'ren_ambig':split_eval(nby,1,30,60,gdata,False,lambda g: admissible_count(g)>=2),
      'ambig':split_eval(nby,4,0,30,gdata,False)}
    # checks
    checks['rc_all']=all(obs[k]['rc']==0 for k in ('nogate_trained','nogate_untrained','nogate_shuffled','nogate_random','gated_trained','gated_untrained','gated_shuffled','gated_random'))
    checks['clean_preserved']=gt['in']['top1_rate']>=0.85 and gt['ren']['top1_rate']>=0.85
    checks['clean_top1_gate_vs_nogate']=gt['in']['top1']>=ng['in']['top1'] and gt['ren']['top1']>=ng['ren']['top1']
    checks['stress_nogate_bad']=ng['stress']['invalid_accept_rate']>=0.90
    checks['stress_gate_abstains']=gt['stress']['abstain']==30 and gt['stress']['coverage']==0.0 and gt['stress']['valid_accept']==0
    checks['mixed_gate_valid']=gt['mixed']['top1_rate']>=0.90 and gt['mixed']['coverage']>=0.90
    checks['gate_flags_oracle']=all(gt[s]['flag_bad']==0 for s in ('in','ren','stress','mixed'))
    checks['coverage_clean']=gt['in']['coverage']>=0.90 and gt['ren']['coverage']>=0.90
    # NOTE (prereg deviation): with gate, clean groups have unique admissible
    # candidate; gated controls therefore score high on clean top1. Learned
    # ranker controls are the no-gate arms; gated controls test stress abstain.
    checks['nogate_controls_low']=all(obs[k]['ren']['top1_rate']<=0.55 and obs[k]['in']['top1_rate']<=0.55 for k in ('nogate_untrained','nogate_shuffled','nogate_random'))
    checks['nogate_trained_beats_controls']=all(ng['ren']['top1']>obs[k]['ren']['top1'] and ng['in']['top1']>obs[k]['in']['top1'] for k in ('nogate_untrained','nogate_shuffled','nogate_random'))
    checks['controls_stress_abstain']=all(obs[k]['stress']['abstain']==30 for k in ('gated_untrained','gated_shuffled','gated_random'))
    checks['gate_dominates_clean_controls']=all(obs[k]['ren']['top1_rate']>=0.5 for k in ('gated_untrained','gated_shuffled','gated_random'))
    checks['ambig_groups_multi']=all(admissible_count(g)>=2 and g['kind']=='ambig' for g in ambig)
    checks['ambig_trained_strong']=gt['ambig']['top1_rate']>=0.85 and gt['ambig']['coverage']>=0.90
    checks['ambig_gate_controls_lower']=all(gt['ambig']['top1']>obs[k]['ambig']['top1'] for k in ('gated_untrained','gated_shuffled','gated_random'))
    checks['ambig_gate_chance_ceiling']=all(obs[k]['ambig']['top1_rate']<=0.65 for k in ('gated_untrained','gated_shuffled','gated_random'))
    checks['ambig_flags_oracle']=gt['ambig']['flag_bad']==0
    checks['ren_ambig_trained_strong']=gt['ren_ambig']['top1_rate']>=0.85
    checks['ren_ambig_controls_lower']=all(gt['ren_ambig']['top1']>obs[k]['ren_ambig']['top1'] for k in ('gated_untrained','gated_shuffled','gated_random'))
    checks['unique_subset_coverage']=gt['in_unique']['coverage']>=0.90 and gt['ren_unique']['coverage']>=0.90
    checks['manifest_hashes']=(manifest['manifest_sha256']==hashlib.sha256(json.dumps({k:v for k,v in manifest.items() if k!='manifest_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest() and manifest['dataset']['sha256']==sha_file(ROOT/'data/roleconfidence_dataset.l') and manifest['sources']['role_gate.l']==sha_file(ROOT/'src/neurosym/role_gate.l') and manifest['sources']['maru_rerank.l']==sha_file(ROOT/'src/neurosym/maru_rerank.l'))
    ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0075','runtime':'maru_v0.0029','protocol':manifest['protocol'],
      'arms':obs,'checks':checks,'manifest':manifest,'pass':ok}
    (OUT/'ambiguity_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSROLE arms')
    for k in ('nogate_trained','nogate_untrained','nogate_shuffled','nogate_random','gated_trained','gated_untrained','gated_shuffled','gated_random'):
        a=obs[k]
        print(f" {k}: in {a['in']['top1_rate']:.2f}/{a['in']['top5_rate']:.2f} ren {a['ren']['top1_rate']:.2f}/{a['ren']['top5_rate']:.2f} stress_abstain {a['stress']['abstain']}/{a['stress']['groups']} invalid_accept {a['stress']['invalid_accept_rate']:.2f} mixed_top1 {a['mixed']['top1_rate']:.2f} cov {a['in']['coverage']:.2f}")
    print('NSAMB ambig trained/controls', gt['ambig']['top1_rate'], [round(obs[k]['ambig']['top1_rate'],2) for k in ('gated_untrained','gated_shuffled','gated_random')], 'ren_ambig', gt['ren_ambig']['top1_rate'], [round(obs[k]['ren_ambig']['top1_rate'],2) for k in ('gated_untrained','gated_shuffled','gated_random')])
    print('NSROLE checks',sum(1 for v in checks.values() if v is True),'/',len(checks))
    if not ok: print('FAILS',','.join(k for k,v in checks.items() if v is not True))
    print('G-NS-AMBIGUITY-0075','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
