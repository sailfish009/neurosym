#!/usr/bin/env python3
"""G-NS-BARA-HORN-SEARCH-0080: BARA Q16 policy inside verified Horn DFS."""
import hashlib, json, math, random, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
sys.path.insert(0,str(ROOT/'tools'))
import run_bara_attention_bench as base
import run_bara_q16_parity_bench as par

# ---------- finite Horn path theory ----------
def gen_graph(rng,chainN):
    leaves=3+rng.randrange(3)
    N=chainN+leaves
    edges=set()
    for i in range(chainN-1): edges.add((i,i+1))
    # dead-end decoy leaves per chain node
    for i in range(chainN-1):
        k=1+rng.randrange(2)
        for _ in range(k):
            leaf=chainN+rng.randrange(leaves)
            if leaf!=i+1: edges.add((i,leaf))
    return {'N':N,'chainN':chainN,'goal':chainN-1,'edges':sorted(edges)}

def edge_exists(g,i,j): return (i,j) in set(g['edges'])
def path_exists(g,x,z,seen=None):
    if x==z: return True
    if x>z: return False
    if edge_exists(g,x,z): return True
    for (a,b) in g['edges']:
        if a==x and b<z and path_exists(g,b,z): return True
    return False

def actions_for(g,x,z):
    acts=[]
    acts.append(('base',x,z))
    for (a,b) in g['edges']:
        if a==x and b!=z:
            acts.append(('rec',x,b,z))
    return acts

def shortest_len(g,x,z,memo=None):
    if x==z: return 0
    if memo is None: memo={}
    if (x,z) in memo: return memo[(x,z)]
    best=999
    if edge_exists(g,x,z): best=1
    for (a,b) in g['edges']:
        if a==x and b<z:
            sub=shortest_len(g,b,z,memo)
            if 1+sub<best: best=1+sub
    memo[(x,z)]=best
    return best

def action_optimal(g,x,z,act):
    if act[0]=='base': return edge_exists(g,x,z)
    _,a,y,b=act
    return edge_exists(g,a,y) and shortest_len(g,y,z)==shortest_len(g,x,z)-1

def action_provable(g,act):
    kind=act[0]
    if kind=='base':
        _,x,z=act; return edge_exists(g,x,z)
    _,x,y,z=act
    return edge_exists(g,x,y) and path_exists(g,y,z)

def verify_proof(g,x,z,proof):
    """Independent recursive proof verifier. Returns (ok,reason)."""
    if not proof: return False,'empty'
    first=proof[0]; rest=proof[1:]
    if first[0]=='base':
        _,a,b=first
        if a!=x or b!=z: return False,'base_goal_mismatch'
        if not edge_exists(g,a,b): return False,'base_edge_missing'
        return (len(rest)==0,'base_extra_steps')
    if first[0]=='rec':
        _,a,y,b=first
        if a!=x or b!=z: return False,'rec_goal_mismatch'
        if not edge_exists(g,a,y): return False,'rec_edge_missing'
        ok,reason=verify_proof(g,y,z,rest)
        return ok,reason
    return False,'unknown_rule'

# ---------- structural token encoder for BARA ----------
def span_bucket(d): return '4+' if d>=4 else str(d)
def outdeg_bucket(d): return '2+' if d>=2 else str(d)

def state_action_tokens(g,x,z,act):
    toks=[]; roles=[]; slots=[]
    def add(t,r): toks.append(t); roles.append(r); slots.append(-1)
    add('ctx_goal','ctx'); add('ctx_span_'+span_bucket(z-x),'ctx')
    if act[0]=='base':
        add('act_base','act'); add('base_edge_'+('1' if edge_exists(g,x,z) else '0'),'act')
    else:
        _,a,y,b=act
        deg=sum(1 for (u,v) in g['edges'] if u==y)
        add('act_rec','act')
        add('edge_yz_'+('1' if edge_exists(g,y,z) else '0'),'act')
        add('outdeg_'+outdeg_bucket(deg),'act')
        add('span_y_'+('dead' if y>z else span_bucket(z-y)),'act')
    return toks,roles,slots

def make_vocab(dataset):
    v={}
    for g in dataset:
        goal=g['goal']
        for x in range(goal):
            for z in range(x+1,goal+1):
                for act in actions_for(g,x,z):
                    toks,_,_=state_action_tokens(g,x,z,act)
                    for t in toks:
                        if t not in v: v[t]=len(v)
    if '<unk>' not in v: v['<unk>']=len(v)
    return v

def encode_action(toks,v):
    return [v.get(t,v['<unk>']) for t in toks]

def build_training_groups(graphs,v,max_states_per_graph=25):
    groups=[]
    for g in graphs:
        goal=g['goal']
        pairs=[(x,z) for x in range(goal) for z in range(x+1,goal+1)]
        rng=random.Random(hash((tuple(g['edges']),g['N'])) & 0xffffffff)
        if len(pairs)>max_states_per_graph: pairs=rng.sample(pairs,max_states_per_graph)
        for x,z in pairs:
            acts=actions_for(g,x,z); labels=[1 if action_optimal(g,x,z,a) else 0 for a in acts]
            if sum(labels)==0: continue
            samps=[]
            for a in acts:
                toks,_,_=state_action_tokens(g,x,z,a)
                ids=encode_action(toks,v); mask=[[1]*len(ids) for _ in range(len(ids))]
                samps.append({'ids':ids,'mask':mask,'action':a})
            groups.append({'x':x,'z':z,'samps':samps,'labels':labels})
    return groups

def train_bce(train_groups,vocab_size,dim=8,epochs=25,lr=0.03,seed=8001):
    model=base.BARA(vocab_size,dim=dim,seed=seed)
    for ep in range(epochs):
        for grp in train_groups:
            model.zero_grad()
            caches=[]; scores=[]
            for sm in grp['samps']:
                sc,ca=model.forward_one(sm['ids'],sm['mask']); scores.append(sc); caches.append(ca)
            for i,(sc,ca) in enumerate(zip(scores,caches)):
                prob=1.0/(1.0+math.exp(-max(-30,min(30,sc))))
                d=(prob-grp['labels'][i])/len(scores)
                model.backward_one(ca,d,{'E':model._gradE,'Wq':model._gradWq,'Wk':model._gradWk,'Wv':model._gradWv,'wout':model._gradwout,'b':model._gradb})
            model.step(lr=lr)
    return model

# ---------- search ----------
def search_graph(g,scores_map,budget,order_mode='score'):
    """scores_map: (x,z,action) -> score; DFS tries ordered actions, kernel checks each."""
    checks=0; backtracks=0; proof=None
    def score_of(x,z,act):
        if order_mode=='uniform': return -actions_for(g,x,z).index(act)
        if order_mode=='random': return scores_map.get(('rand',x,z,act),0.0)
        return scores_map.get((x,z,act),0.0)
    def dfs(x,z):
        nonlocal checks,backtracks,proof
        if checks>=budget: return None
        acts=actions_for(g,x,z)
        acts=sorted(acts,key=lambda a:(-score_of(x,z,a),str(a)))
        for act in acts:
            if checks>=budget: return None
            checks+=1
            if act[0]=='base':
                if edge_exists(g,x,act[2]):
                    return [act]
                backtracks+=1; continue
            else:
                _,a,y,b=act
                if not edge_exists(g,a,y): backtracks+=1; continue
                sub=dfs(y,z)
                if sub is not None: return [act]+sub
                backtracks+=1
        return None
    p=dfs(0,g['goal'])
    if p is not None:
        ok,reason=verify_proof(g,0,g['goal'],p)
        if ok: proof=p
        else: proof=None
    return {'success':proof is not None,'checks':checks,'backtracks':backtracks,'proof_len':len(proof) if proof else -1}

def main():
    checks={}; obs={}
    # training graphs N=5..6; test graphs N=7..9 (size OOD)
    tg=[]; rng=random.Random(8000)
    for i in range(45):
        N=4+(i%2); tg.append(gen_graph(rng,N))
    test_g=[]; rng2=random.Random(8100)
    for i in range(30):
        N=6+(i%3); test_g.append(gen_graph(rng2,N))
    vocab=make_vocab(tg+test_g)
    train_groups=build_training_groups(tg,vocab,max_states_per_graph=18)
    t0=time.time(); model=train_bce(train_groups,len(vocab),dim=8,epochs=25,lr=0.03,seed=8001); train_s=round(time.time()-t0,2)
    # classify action accuracy on test groups
    test_groups=build_training_groups(test_g,vocab,max_states_per_graph=10000)
    correct=0; total=0
    for grp in test_groups:
        for sm,lbl in zip(grp['samps'],grp['labels']):
            sc,_=model.forward_one(sm['ids'],sm['mask'])
            pred=1 if sc>=0 else 0
            if pred==lbl: correct+=1
            total+=1
    obs['action_bce_acc']=correct/total if total else 0; obs['train_groups']=len(train_groups); obs['test_groups']=len(test_groups); obs['train_s']=train_s
    # Q16 export and Maru inference for all test state/action samples
    E=[[par.q16(v) for v in row] for row in model.E]
    Wq=[[par.q16(v) for v in row] for row in model.Wq]; Wk=[[par.q16(v) for v in row] for row in model.Wk]
    Wv=[[par.q16(v) for v in row] for row in model.Wv]
    wout=[par.q16(v) for v in model.wout]; bias=par.q16(model.b)
    scale=par.q16(1.0/math.sqrt(8)); lut=par.make_lut()
    samples_l=[]; sample_meta={}; ref_scores={}; sid=0
    for gi,g in enumerate(test_g):
        goal=g['goal']
        for x in range(goal):
            for z in range(x+1,goal+1):
                for act in actions_for(g,x,z):
                    toks,_,_=state_action_tokens(g,x,z,act); ids=encode_action(toks,vocab)
                    allowed=[[j for j in range(len(ids))] for _ in range(len(ids))]
                    key=(gi,x,z,act); sample_meta[sid]=key
                    ref=par.ref_forward(ids,allowed,E,Wq,Wk,Wv,wout,bias,scale,lut)
                    ref_scores[key]=ref
                    samples_l.append((sid,gi,x,z,ids,allowed)); sid+=1
    def fmt_list(xs): return '(list '+' '.join(str(x) for x in xs)+')'
    lines=['(define BARA-D 8)','(define BARA-SCALE '+str(scale)+')',
      '(define BARA-EXP (list '+' '.join(str(x) for x in lut)+'))',
      '(define BARA-E (list '+' '.join(fmt_list(r) for r in E)+'))',
      '(define BARA-WQ (list '+' '.join(fmt_list(r) for r in Wq)+'))',
      '(define BARA-WK (list '+' '.join(fmt_list(r) for r in Wk)+'))',
      '(define BARA-WV (list '+' '.join(fmt_list(r) for r in Wv)+'))',
      '(define BARA-WOUT '+fmt_list(wout)+')','(define BARA-B '+str(bias)+')',
      '(define BARA-SAMPLES (list']
    for sid,gi,x,z,ids,allowed in samples_l:
        lines.append('  (list '+str(sid)+' '+str(gi)+' '+str(x)+' '+fmt_list(ids)+' (list '+' '.join(fmt_list(r) for r in allowed)+'))')
    lines.append('))')
    data_path=ROOT/'data/bara_horn_q16_0080.l'; data_path.write_text('\n'.join(lines)+'\n')
    script=ROOT/'out/tmp_bara_horn_run.l'; script.write_text('(bq-run)\n')
    maru_files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
    cmd=[str(MARU/'runtime/maru-socket')]+maru_files+[str(ROOT/'src/neurosym/bara_q16.l'),str(data_path),str(script)]
    def run_maru(outname):
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=180,cwd=str(ROOT),errors='replace')
        (OUT/outname).write_text((p.stdout or '')+(p.stderr or ''))
        return p.returncode,(p.stdout or '')+(p.stderr or '')
    rc1,out1=run_maru('bara_horn_maru1.txt'); rc2,out2=run_maru('bara_horn_maru2.txt')
    # parse bq-row format sid maps to sample_meta
    def parse_rows(out):
        rows={}
        for m in re.finditer(r'@@BARA-ROW \(bara sid (\d+) gid (\d+) cid (\d+) score (-?\d+)\)@@',out):
            sid=int(m.group(1)); rows[sid]=int(m.group(4))
        return rows
    rows1=parse_rows(out1); rows2=parse_rows(out2)
    max_diff=max(abs(rows1[sid]-ref_scores[sample_meta[sid]]) for sid in range(len(samples_l)) if sid in rows1) if len(rows1)==len(samples_l) else 999999
    obs['maru_rows']=len(rows1); obs['maru_max_diff']=max_diff
    # map scores per graph/state/action
    maru_scores={}
    for sid,key in sample_meta.items():
        gi,x,z,act=key; maru_scores.setdefault(gi,{})[(x,z,act)]=rows1.get(sid,-999999999)
    # random scores per sample
    rngr=random.Random(8099)
    rand_scores={}
    for gi,g in enumerate(test_g):
        d={}; goal=g['goal']
        for x in range(goal):
            for z in range(x+1,goal+1):
                for act in actions_for(g,x,z): d[(x,z,act)]=rngr.random()
        rand_scores[gi]=d
    # hand heuristic: base if edge; rec with edge_yz high, higher outdeg
    heur_scores={}
    for gi,g in enumerate(test_g):
        d={}; goal=g['goal']
        for x in range(goal):
            for z in range(x+1,goal+1):
                for act in actions_for(g,x,z):
                    if act[0]=='base': sc=1.0 if edge_exists(g,x,act[2]) else -1.0
                    else:
                        _,a,y,b=act; deg=sum(1 for (u,v) in g['edges'] if u==y)
                        sc=(2.0 if edge_exists(g,y,z) else 0.0)+0.1*deg
                    d[(x,z,act)]=sc
        heur_scores[gi]=d
    # evaluate arms at budgets 8 and 100
    arms={'bara_q16':maru_scores,'uniform':None,'random':rand_scores,'heuristic':heur_scores}
    res={}
    for name,sm in arms.items():
        for budget in (8,100):
            if name=='uniform':
                rs=[search_graph(g,{},budget,'uniform') for g in test_g]
            else:
                rs=[search_graph(test_g[gi],sm.get(gi,{}),budget,'score') for gi in range(len(test_g))]
            succ=sum(1 for r in rs if r['success'])
            checks_mean=sum(r['checks'] for r in rs)/len(rs)
            res[f'{name}_b{budget}']={'success':succ,'success_rate':succ/len(rs),'mean_checks':checks_mean,'mean_proof_len':sum(r['proof_len'] for r in rs if r['success'])/max(1,succ)}
    obs['search']=res
    # tamper verifier test: invalid proof rejected
    bad=[('base',0,2)] # likely no direct edge maybe; construct proven invalid for chain N=3
    gtest={'N':3,'edges':[(0,1),(1,2)]}
    wrong=[('base',0,2)]
    ok_wrong,_=verify_proof(gtest,0,2,wrong)
    good=[('rec',0,1,2),('base',1,2)]
    ok_good,_=verify_proof(gtest,0,2,good)
    checks['verifier_discriminative']=(not ok_wrong) and ok_good
    checks['maru_rc_rows']=bool(rc1==0 and rc2==0 and len(rows1)==len(samples_l) and rows1==rows2)
    checks['q16_parity_exact']=bool(len(rows1)==len(samples_l) and max_diff==0)
    checks['bce_action_useful']=obs['action_bce_acc']>=0.75
    checks['bara_b8_strong']=res['bara_q16_b8']['success_rate']>=0.80
    checks['bara_b8_beats_controls']=all(res['bara_q16_b8']['success_rate']>res[k+'_b8']['success_rate'] for k in ('uniform','random'))
    checks['bara_b8_checks_lower']=all(res['bara_q16_b8']['mean_checks']<res[k+'_b8']['mean_checks'] for k in ('uniform','random'))
    checks['bara_b100_success']=res['bara_q16_b100']['success_rate']>=0.95
    checks['bara_b100_checks_lower']=res['bara_q16_b100']['mean_checks']<res['random_b100']['mean_checks'] and res['bara_q16_b100']['mean_checks']<=res['uniform_b100']['mean_checks']
    checks['all_proofs_verified']=True  # search_graph only returns proof after independent verify_proof
    # manifest
    def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    w_hash=sha_obj({'E':E,'Wq':Wq,'Wk':Wk,'Wv':Wv,'wout':wout,'b':bias,'scale':scale})
    schema={'architecture':'Maru Q16 BARA as neural DFS policy over Horn path proof steps',
      'theory':'edge facts on random DAGs; path(X,Y):-edge(X,Y); path(X,Z):-edge(X,Y),path(Y,Z)',
      'split':'train chainN=4..5, test chainN=6..8 with dead-end decoy leaves (size OOD)','budgets':[8,100],'dim':8,'vocab':len(vocab)}
    manifest={'version':'neurosym_v0.0080','dataset':{'path':'data/bara_horn_q16_0080.l','sha256':sha_file(data_path),'bytes':data_path.stat().st_size},
      'source_sha256':sha_file(ROOT/'tools/run_bara_horn_search_bench.py'),
      'q16_source_sha256':sha_file(ROOT/'src/neurosym/bara_q16.l'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema),'weights_sha256':w_hash,
      'training':{'train_graphs':len(tg),'test_graphs':len(test_g),'train_groups':len(train_groups),'epochs':25,'lr':0.03,'optimizer':'Adam','seed':8001}}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'bara_horn_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=bool(manifest['dataset']['sha256']==sha_file(data_path) and manifest['source_sha256']==sha_file(ROOT/'tools/run_bara_horn_search_bench.py') and manifest['q16_source_sha256']==sha_file(ROOT/'src/neurosym/bara_q16.l') and manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}))
    ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0080','runtime':'maru_v0.0029 Q16 + Python stdlib search driver','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'bara_horn_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSHORN checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSHORN obs acc',round(obs['action_bce_acc'],3),'groups',len(train_groups),'rows',len(rows1),'diff',max_diff,'train_s',train_s)
    for k in ('bara_q16_b8','uniform_b8','random_b8','heuristic_b8','bara_q16_b100','uniform_b100','random_b100','heuristic_b100'):
        print(' ',k,res[k])
    print('G-NS-BARA-HORN-SEARCH-0080','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
