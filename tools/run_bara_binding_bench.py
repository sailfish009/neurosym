#!/usr/bin/env python3
"""G-NS-BARA-SLOT-BINDING-0077: connector-slot binding isolates mask."""
import hashlib, itertools, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools'))
import run_bara_attention_bench as base

TYPES=['A','B','C','D','E']

def gen_binding_group(rng):
    ctx=rng.sample(TYPES,3)
    def mk(pred_ok, ar_ok, vals):
        return {'pred_ok':pred_ok,'ar_ok':ar_ok,'vals':tuple(vals)}
    correct=mk(1,1,ctx)
    cands=[correct]
    for p in itertools.permutations(range(3)):
        if p==(0,1,2): continue
        vals=[ctx[p[i]] for i in range(3)]
        c=mk(1,1,vals)
        if c not in cands: cands.append(c)
    # malformed candidates: wrong connector label and/or pred/arity
    extra=[mk(1,1,('X',ctx[1],ctx[2])), mk(0,1,ctx), mk(1,0,ctx), mk(0,0,ctx)]
    for c in extra:
        if c not in cands: cands.append(c)
    cands=cands[:8]; rng.shuffle(cands)
    pos=cands.index(correct)
    return {'ctx':ctx,'cands':cands,'pos':pos,'correct':correct,'kind':'binding'}

def admissible_bind(g,c):
    return c['pred_ok']==1 and c['ar_ok']==1 and tuple(c['vals'])==tuple(g['ctx'])

def tokens_for(g,c):
    toks=[]; roles=[]; slots=[]
    def add(t,r,sl=-1): toks.append(t); roles.append(r); slots.append(sl)
    add('ctx_pred','pred'); add('cand_pred_ok' if c['pred_ok'] else 'cand_pred_no','pred')
    add('ctx_arity','arity'); add('cand_arity_ok' if c['ar_ok'] else 'cand_arity_no','arity')
    for i in range(3):
        add('ctx_val_'+g['ctx'][i],'ctx_arg',i)
    for i in range(3):
        add('cand_val_'+c['vals'][i],'cand_arg',i)
    return toks,roles,slots

def bind_mask(roles,slots,mode='bara'):
    N=len(roles)
    if mode!='bara': return [[1]*N for _ in range(N)]
    M=[[0]*N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i==j: M[i][j]=1; continue
            a,b=roles[i],roles[j]
            if {a,b}=={'pred'}: M[i][j]=1
            elif {a,b}=={'arity'}: M[i][j]=1
            elif a=='ctx_arg' and b=='cand_arg' and slots[i]==slots[j]: M[i][j]=1
            elif a=='cand_arg' and b=='ctx_arg' and slots[i]==slots[j]: M[i][j]=1
    return M

def make_vocab(groups):
    v={}
    for g in groups:
        for c in g['cands']:
            toks,_,_=tokens_for(g,c)
            for t in toks:
                if t not in v: v[t]=len(v)
    if '<unk>' not in v: v['<unk>']=len(v)
    return v

def prep_bind(groups,vocab,mode):
    data=[]
    for g in groups:
        samps=[]
        for c in g['cands']:
            toks,roles,slots=tokens_for(g,c)
            ids=[vocab.get(t,vocab['<unk>']) for t in toks]
            samps.append({'ids':ids,'mask':bind_mask(roles,slots,mode),'raw':c})
        data.append({'group':g,'samps':samps})
    return data

def eval_bind(model,data):
    n=0; t1=0; t5=0; sound=0
    for item in data:
        g=item['group']; scores=[]
        for sm in item['samps']:
            sc,_=model.forward_one(sm['ids'],sm['mask']); scores.append(sc)
        order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
        if order and order[0]==g['pos']: t1+=1
        if g['pos'] in order[:5]: t5+=1
        if order and admissible_bind(g,g['cands'][order[0]]): sound+=1
        n+=1
    return {'groups':n,'top1':t1,'top5':t5,'sound':sound,'top1_rate':t1/n if n else 0,'top5_rate':t5/n if n else 0,'sound_rate':sound/n if n else 0}

def flat_bind_prep(groups,tv):
    out=[]
    for g in groups:
        samps=[]
        for c in g['cands']:
            toks,_,_=tokens_for(g,c)
            ids=[]; idset=set()
            for t in toks:
                if t in tv: idset.add(tv[t])
            for i in range(len(toks)-1):
                a,b=toks[i],toks[i+1]
                if a in tv and b in tv: idset.add(1000+((tv[a]*31+tv[b])%300))
            samps.append({'ids':sorted(idset),'raw':c})
        out.append({'group':g,'samps':samps})
    return out

def eval_flat_bind(model,data):
    n=0;t1=0;t5=0;sound=0
    for item in data:
        g=item['group']; scores=[model.score(sm['ids']) for sm in item['samps']]
        order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
        if order and order[0]==g['pos']: t1+=1
        if g['pos'] in order[:5]: t5+=1
        if order and admissible_bind(g,g['cands'][order[0]]): sound+=1
        n+=1
    return {'groups':n,'top1':t1,'top5':t5,'sound':sound,'top1_rate':t1/n,'top5_rate':t5/n,'sound_rate':sound/n}

def main():
    checks={}; obs={}
    train=[gen_binding_group(random.Random(7701+i)) for i in range(100)]
    test=[gen_binding_group(random.Random(7801+i)) for i in range(30)]
    # structural oracle: permutation distractors have identical candidate token multiset
    from collections import Counter
    multiset_ok=True
    for g in train+test:
        corr_t=Counter(tokens_for(g,g['correct'])[0])
        for c in g['cands']:
            if c['pred_ok']==1 and c['ar_ok']==1 and c!=g['correct'] and all(v!='X' for v in c['vals']):
                if Counter(tokens_for(g,c)[0])!=corr_t: multiset_ok=False
    checks['permutation_multiset_identity']=multiset_ok
    ds={'train':train,'test':test}
    ds_path=ROOT/'data/bara_binding_0077.json'; ds_path.write_text(json.dumps(ds,separators=(',',':')))
    def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    vocab=make_vocab(train)
    Bt=prep_bind(train,vocab,'bara'); Bi=prep_bind(test,vocab,'bara')
    Ut=prep_bind(train,vocab,'full'); Ui=prep_bind(test,vocab,'full')
    t0=time.time(); mb=base.train_model(Bt,dim=8,epochs=30,lr=0.025,seed=7701,vocab_size=len(vocab)); tb=round(time.time()-t0,2)
    t0=time.time(); mu=base.train_model(Ut,dim=8,epochs=30,lr=0.025,seed=7702,vocab_size=len(vocab)); tu=round(time.time()-t0,2)
    train_shuf=[]
    for gid,g in enumerate(train):
        pos=(g['pos']+1+(gid%(len(g['cands'])-1)))%len(g['cands'])
        g2=dict(g); g2['pos']=pos; train_shuf.append(g2)
    BSt=prep_bind(train_shuf,vocab,'bara')
    t0=time.time(); ms=base.train_model(BSt,dim=8,epochs=30,lr=0.025,seed=7703,vocab_size=len(vocab)); ts=round(time.time()-t0,2)
    obs['bara_masked_trained']={'in':eval_bind(mb,Bi),'train_s':tb}
    obs['bara_unmasked_trained']={'in':eval_bind(mu,Ui),'train_s':tu}
    obs['bara_shuffled']={'in':eval_bind(ms,Bi),'train_s':ts}
    # flat literal token/bigram linear reference
    ftv={}
    for g in train:
        for c in g['cands']:
            for t in tokens_for(g,c)[0]:
                if t not in ftv: ftv[t]=len(ftv)
    Ft=flat_bind_prep(train,ftv); Fi=flat_bind_prep(test,ftv)
    t0=time.time(); mf=base.train_flat(Ft,1300,epochs=60,lr=0.05,seed=7704); tf=round(time.time()-t0,2)
    obs['flat_trained']={'in':eval_flat_bind(mf,Fi),'train_s':tf}
    ut=[]
    for sd in range(7704,7712):
        m0=base.BARA(len(vocab),dim=8,seed=sd); ut.append(eval_bind(m0,Bi))
    obs['bara_untrained']={'in':ut[0],'mean':{'top1_rate':sum(x['top1_rate'] for x in ut)/8,'top5_rate':sum(x['top5_rate'] for x in ut)/8,'sound_rate':sum(x['sound_rate'] for x in ut)/8},'seeds':8}
    def rand_eval(seed):
        rng=random.Random(seed); t1=t5=sound=0; n=0
        for g in test:
            sc=[rng.random() for _ in g['cands']]; order=sorted(range(8),key=lambda i:(-sc[i],i))
            if order[0]==g['pos']: t1+=1
            if g['pos'] in order[:5]: t5+=1
            if admissible_bind(g,g['cands'][order[0]]): sound+=1
            n+=1
        return {'groups':n,'top1':t1,'top5':t5,'sound':sound,'top1_rate':t1/n,'top5_rate':t5/n,'sound_rate':sound/n}
    rr=[rand_eval(7800+i) for i in range(5)]
    obs['random']={'in':rr[0],'mean':{'top1_rate':sum(x['top1_rate'] for x in rr)/5,'top5_rate':sum(x['top5_rate'] for x in rr)/5,'sound_rate':sum(x['sound_rate'] for x in rr)/5}}
    w_hash=sha_obj({'E':mb.E,'Wq':mb.Wq,'Wk':mb.Wk,'Wv':mb.Wv,'wout':mb.wout,'b':mb.b})
    schema={'architecture':'BARA connector-slot binding: learned embeddings/QKV, slot mask ctx_arg_i<->cand_arg_i, residual mean pooling, linear readout',
      'dim':8,'vocab':len(vocab),'task':'3 connector slots, 5-symbol type alphabet, 5 permutation distractors with identical token multiset + 2 malformed'}
    manifest={'version':'neurosym_v0.0077','dataset':{'path':'data/bara_binding_0077.json','sha256':sha_file(ds_path),'bytes':ds_path.stat().st_size},
      'source_sha256':sha_file(ROOT/'tools/run_bara_binding_bench.py'),'base_source_sha256':sha_file(ROOT/'tools/run_bara_attention_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema),
      'training':{'train_groups':100,'test_groups':30,'dim':8,'epochs':30,'lr':0.025,'optimizer':'Adam','seed':7701},
      'weights_sha256':w_hash}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'bara_binding_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    bm=obs['bara_masked_trained']['in']; bu=obs['bara_unmasked_trained']['in']; utm=obs['bara_untrained']['mean']; rm=obs['random']['mean']
    checks['masked_in_strong']=bm['top1_rate']>=0.85
    checks['masked_sound']=bm['sound_rate']>=0.95
    checks['unmasked_tie_bound']=bu['top1_rate']<=0.50
    checks['mask_advantage']=bm['top1_rate']-bu['top1_rate']>=0.40
    checks['masked_beats_controls']=bm['top1_rate']>max(utm['top1_rate'],obs['bara_shuffled']['in']['top1_rate'],rm['top1_rate'])
    checks['controls_low']=all(x<=0.60 for x in (utm['top1_rate'],obs['bara_shuffled']['in']['top1_rate'],rm['top1_rate']))
    rep1=eval_bind(mb,Bi); rep2=eval_bind(mb,Bi)
    checks['deterministic']=rep1==rep2
    checks['flat_reference_recorded']=bool('flat_trained' in obs)
    checks['manifest_hashes']=bool(manifest['dataset']['sha256']==sha_file(ds_path) and manifest['source_sha256']==sha_file(ROOT/'tools/run_bara_binding_bench.py') and manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}) and len(w_hash)==64)
    ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0077','runtime':'pure Python stdlib CPU (no torch/numpy/GPU)','arms':obs,'checks':checks,'manifest':manifest,'pass':ok}
    (OUT/'bara_binding_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSBIND arms')
    for k in ('bara_masked_trained','bara_unmasked_trained','flat_trained','bara_shuffled'):
        a=obs[k]['in']; print(f" {k}: in {a['top1_rate']:.2f}/{a['top5_rate']:.2f} sound {a['sound_rate']:.2f} train_s {obs[k]['train_s']}")
    print(' untrained mean',round(utm['top1_rate'],2),'random mean',round(rm['top1_rate'],2))
    print('NSBIND checks',sum(1 for v in checks.values() if v is True),'/',len(checks))
    if not ok: print('FAILS',','.join(k for k,v in checks.items() if v is not True))
    print('G-NS-BARA-SLOT-BINDING-0077','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
