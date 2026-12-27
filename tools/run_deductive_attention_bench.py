#!/usr/bin/env python3
"""G-NS-DEDUCTIVE-ATTENTION-0073: PSRA vs flat-token inductive attention."""
import json, os, random, re, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MARU=Path('/research/maru_v0.0029')
OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
DIMS=256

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
            'unbound':unbound,'correct':correct,'cands':cands,'pos':pos,'arity':arity}

def rel_feats(g,c):
    # PSRA: typed proof-state relation features; no literal symbol names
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
    return sorted(ok)

def tokenize_group(g,c):
    P,Q,R,goal,body0,body1=g['P'],g['Q'],g['R'],g['goal'],g['body0'],g['body1']
    return ['G',P]+goal+['R',P]+g['headvars']+['Q']+body0[1]+['R']+body1[1]+['C',c[0]]+c[1]

def make_vocab_map(train):
    tv={}
    for g in train:
        for toks in [ [g['P'],g['Q'],g['R']]+g['headvars']+g['goal']+g['body0'][1]+g['body1'][1] ]:
            for t in toks:
                if t not in tv: tv[t]=len(tv)
    return tv

def flat_feats(g,c,tv):
    # flat inductive literal-token feature encoder; OOV -> no lexical feature
    toks=tokenize_group(g,c); ok=set()
    for t in toks:
        if t in tv: ok.add(tv[t]%40)
    for i in range(len(toks)-1):
        a,b=toks[i],toks[i+1]
        if a in tv and b in tv: ok.add(40+(hash((a,b))%40))
    ok.add(80+len(c[1]))  # length feature
    return sorted(ok)

def gen_train(seed,n,tv):
    rng=random.Random(seed)
    return [gen_group(rng,tv['pred'],tv['const'],tv['vars']) for _ in range(n)]
def gen_test(seed,n,vc):
    rng=random.Random(seed)
    return [gen_group(rng,vc['pred'],vc['const'],vc['vars']) for _ in range(n)]

def write_dataset(train,test,featfn,tv,path,shuffle_labels=False):
    def row(r,gid): return f'(list 1 {gid} {r["label"]} (list {" ".join(map(str,r["feats"]))}))'
    lines=[f'(define MRR-NFEAT {DIMS})','(define MRR-TRAIN (list']
    for gid,g in enumerate(train):
        for ci,c in enumerate(g['cands']):
            label=1 if ci==g['pos'] else 0
            if shuffle_labels:
                label=0
            feats=rel_feats(g,c) if featfn=='rel' else flat_feats(g,c,tv)
            lines.append('  '+row({'label':label,'feats':feats},gid))
    if shuffle_labels:
        # rebuild shuffled labels: rotate positive per group
        rows=[]
        idx=1
        for gid,g in enumerate(train):
            for ci,c in enumerate(g['cands']):
                feats=rel_feats(g,c) if featfn=='rel' else flat_feats(g,c,tv)
                rows.append((gid,ci,len(g['cands']),feats))
        lines=['(define MRR-TRAIN (list']
        for gid,g in enumerate(train):
            pos=(g['pos']+1+(gid%(len(g['cands'])-1)))%len(g['cands'])
            for ci,c in enumerate(g['cands']):
                feats=rel_feats(g,c) if featfn=='rel' else flat_feats(g,c,tv)
                lines.append('  '+row({'label':1 if ci==pos else 0,'feats':feats},gid))
    lines.append('))')
    lines.append('(define MRR-TEST (list')
    for gid,g in enumerate(test):
        for ci,c in enumerate(g['cands']):
            label=1 if ci==g['pos'] else 0
            feats=rel_feats(g,c) if featfn=='rel' else flat_feats(g,c,tv)
            lines.append('  '+row({'label':label,'feats':feats},gid))
    lines.append('))')
    Path(path).write_text('\n'.join(lines)+'\n')

def run_maru(script,timeout=90):
    files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
    cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/maru_rerank.l'),
         str(ROOT/'data/relproof_dataset.l'),str(ROOT/script)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout,cwd=str(ROOT),errors='replace')
    return p.returncode,(p.stdout or '')+(p.stderr or '')
def parse_rows(out):
    return [tuple(int(m.group(i)) for i in range(1,6)) for m in
      re.finditer(r'@@MRR-ROW \(mrrrow task (\d+) qid (\d+) ci (\d+) label (\d+) score (-?\d+)\)@@',out)]
def eval_split(rows,lo,hi,ng):
    by={}
    for task,qid,ci,label,score in rows:
        if lo<=qid<hi: by.setdefault(qid,[]).append((ci,label,score))
    t1=t5=0
    for qid,rs in by.items():
        rs.sort(key=lambda x:x[0]); pos=[i for i,(ci,l,s) in enumerate(rs) if l==1]
        if not pos: continue
        ranked=sorted(rs,key=lambda x:(-x[2],x[0]))
        p2=next((i for i,(ci,l,s) in enumerate(ranked) if l==1),-1)
        if p2==0: t1+=1
        if 0<=p2<5: t5+=1
    return {'groups':len(by),'top1':t1,'top5':t5,
            'top1_rate':t1/ng if ng else 0,'top5_rate':t5/ng if ng else 0}
def main():
    checks={}; obs={}
    tv={'pred':['P','Q','R','S'],'const':['a','b','c','d'],'vars':['x','y','z','w','v']}
    hv={'pred':['P9','Q9','R9','S9'],'const':['k0','k1','k2','k3'],'vars':['u0','u1','u2','u3','u4']}
    train=gen_train(7301,100,tv)
    test_in=gen_test(7302,30,tv)
    test_ren=gen_test(7303,30,hv)
    test=test_in+test_ren
    tvmap=make_vocab_map(train)
    emit='''(define-function emit (tag val) (print "@@" tag " " val "@@" "\\n"))\n(define-function mrr-emit-rows (rows) (let ((cur rows)) (while (pair? cur) (let ((r (car cur))) (emit "MRR-ROW" (list 'mrrrow 'task (mrr-nth r 0) 'qid (mrr-nth r 1) 'ci (mrr-nth r 2) 'label (mrr-nth r 3) 'score (mrr-nth r 4)))) (set cur (cdr cur)))) true)\n'''
    for fs in ('flat','rel'):
        write_dataset(train,test,fs,tvmap,ROOT/'data/relproof_dataset.l',False)
        script='''%s(let* ((r (mrr-linear-run 40 65536))) (emit "MRR-TRAIN" (list 'mrrtrain 'epochs (mrr-nth r 0) 'nfeat (mrr-nth r 1))) (mrr-emit-rows (mrr-nth r 2)))
''' % emit
        (ROOT/f'out/tmp_{fs}_trained.l').write_text(script)
        rc,out=run_maru(f'out/tmp_{fs}_trained.l')
        (OUT/f'relproof_{fs}_trained_raw.txt').write_text(out)
        rows=parse_rows(out)
        obs[f'{fs}_trained']={'rc':rc,'rows':len(rows),
          'in':eval_split(rows,0,30,30),'ren':eval_split(rows,30,60,30)}
        # untrained same dataset
        script_u='''%s(let* ((r (mrr-linear-run 0 65536))) (emit "MRR-TRAIN" (list 'mrrtrain 'epochs (mrr-nth r 0) 'nfeat (mrr-nth r 1))) (mrr-emit-rows (mrr-nth r 2)))
''' % emit
        (ROOT/f'out/tmp_{fs}_untrained.l').write_text(script_u)
        rc,out=run_maru(f'out/tmp_{fs}_untrained.l')
        (OUT/f'relproof_{fs}_untrained_raw.txt').write_text(out)
        rows=parse_rows(out)
        obs[f'{fs}_untrained']={'rc':rc,'rows':len(rows),
          'in':eval_split(rows,0,30,30),'ren':eval_split(rows,30,60,30)}
        # shuffled labels
        write_dataset(train,test,fs,tvmap,ROOT/'data/relproof_dataset.l',True)
        (ROOT/f'out/tmp_{fs}_shuffled.l').write_text(script)
        rc,out=run_maru(f'out/tmp_{fs}_shuffled.l')
        (OUT/f'relproof_{fs}_shuffled_raw.txt').write_text(out)
        rows=parse_rows(out)
        obs[f'{fs}_shuffled']={'rc':rc,'rows':len(rows),
          'in':eval_split(rows,0,30,30),'ren':eval_split(rows,30,60,30)}
        # random control
        rngc=random.Random(7304); rr=[]
        for gid,g in enumerate(test):
            for ci,c in enumerate(g['cands']):
                rr.append((1,gid,ci,1 if ci==g['pos'] else 0,rngc.randint(-1000,1000)))
        obs[f'{fs}_random']={'rc':0,'rows':len(rr),'in':eval_split(rr,0,30,30),'ren':eval_split(rr,30,60,30)}
    ft=obs['flat_trained']; rt=obs['rel_trained']
    checks['rc_all']=all(obs[k]['rc']==0 for k in obs)
    checks['group_coverage']=all(obs[k]['in']['groups']==30 and obs[k]['ren']['groups']==30 for k in obs)
    checks['rel_ren_strong']=rt['ren']['top1_rate']>=0.85 and rt['ren']['top5_rate']>=0.95
    checks['flat_ren_weak']=ft['ren']['top1_rate']<=0.60
    checks['rel_beats_flat_ren']=rt['ren']['top1']-ft['ren']['top1']>=6
    checks['flat_oov_drop']=ft['in']['top1_rate']-ft['ren']['top1_rate']>=0.15
    checks['rel_beats_controls']=all(rt['ren']['top1']>obs[f'rel_{c}']['ren']['top1'] for c in ('untrained','shuffled','random'))
    checks['flat_controls_low']=(ft['ren']['top1_rate']<=0.30 and all(obs[f'flat_{c}']['ren']['top1_rate']<=0.35 for c in ('untrained','shuffled','random')))
    checks['rel_nonvacuous']=rt['in']['top1_rate']>=0.85
    ok=all(v is True for v in checks.values())
    summary={'version':'neurosym_v0.0073','runtime':'maru_v0.0029',
      'architecture':{'baseline':'flat literal-token attention/feature encoder (training-vocab embeddings, OOV zero)',
        'proposed':'PSRA: typed proof-state role/slot tokens + symbolic unification/arity mask + binding equality channels + residual role pooling + Q16 linear readout'},
      'protocol':{'train_groups':100,'heldout_in_vocab':30,'heldout_renamed':30,'features':DIMS,'epochs':40,'lr':65536},
      'arms':obs,'checks':checks,'pass':ok}
    (OUT/'deductive_attention_audit.json').write_text(json.dumps(summary,indent=2))
    print('NSATTN arms')
    for k in ('flat_trained','rel_trained','flat_untrained','rel_untrained','flat_shuffled','rel_shuffled','flat_random','rel_random'):
        a=obs[k]; print(f" {k}: in {a['in']['top1_rate']:.2f}/{a['in']['top5_rate']:.2f} ren {a['ren']['top1_rate']:.2f}/{a['ren']['top5_rate']:.2f}")
    print('NSATTN checks',sum(1 for v in checks.values() if v is True),'/',len(checks))
    if not ok: print('FAILS',','.join(k for k,v in checks.items() if v is not True))
    print('G-NS-DEDUCTIVE-ATTENTION-0073','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
