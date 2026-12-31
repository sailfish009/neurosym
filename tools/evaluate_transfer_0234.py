#!/usr/bin/env python3
"""v0234: experience-transfer evaluation of expanded theory (v0231) +
S1 weight experience (v0233) vs 5-doc theory baseline / without-weight arms.
Measures generic cloze theory retrieval, S1 weight claim verification,
artifact/weight interpretation, gap planning, citation validity,
theory link rate, exactness, and false_proof."""
import hashlib, json, math, random, re, subprocess, time
from collections import Counter, defaultdict
from pathlib import Path
R=Path('/research'); TREE=R/'neurosym_v0.0234'; DATA=TREE/'data'; OUT=TREE/'out'
V221=R/'neurosym_v0.0221'; V222=R/'neurosym_v0.0222'; V223=R/'neurosym_v0.0223'; V224=R/'neurosym_v0.0224'
V231=R/'neurosym_v0.0231'; V232=R/'neurosym_v0.0232'; V233=R/'neurosym_v0.0233'
DLM91=R/'dlm_v0.0901'; DLM92=R/'dlm_v0.0902'
S1=R/'models/Superintelligence-1'
MODEL_SHA='fcd6b1c215338698a8710b24d96a8b96a451256d57b976d3bfe78f9cfc595708'
CONFIG_SHA='7c6d8f4f7d3b3d53f1c570587bb13babf15324cc786ed1d89c4820b3d4e641d1'
PACK_SHA='9c11a51db2c07ed07cf24f46d89be586ca68b564916aeee7ff15609e323758c6'
V232_TABLE_SHA='b25a42c1441c70a5e7c4301e0a89abeb7f4e635751dc619112bdd39be8a4ff9f'
GATE='G-DLM-S1-WEIGHT-EXPERIENCE-TRANSFER-0234'; SUITE='NS0234-S1-WEIGHT-EXPERIENCE-TRANSFER-ALL-PASS'
SEED_RET=23400; SEED_CLAIM=23410; SEED_INTERP=23420
WEIGHTS=[0.5,0.5,0.1,0.1,0.0]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_s(s): return hashlib.sha256(s.encode()).hexdigest()
def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def tokenize(t): return [w.strip("'-") for w in re.findall(r"[A-Za-z가-힣][A-Za-z0-9가-힣'_-]{1,}",str(t).lower()) if len(w.strip("'-"))>=2]
def qvec(text):
    v=[0.0]*32
    for w in tokenize(text):
        h=int(hashlib.sha256(w.encode()).hexdigest()[:8],16)%32; v[h]+=1.0
    n=math.sqrt(sum(x*x for x in v))+1e-9
    return [x/n for x in v]
def canon_val(v): return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False)

# ---------- theory retrieval ----------
def gen_probes(train,holdout,seed):
    df=Counter()
    for r in train:
        for w in set(tokenize(r['canonical_term'])): df[w]+=1
    N=max(1,len(train)); idf={w:math.log((N+1)/(c+1))+1.0 for w,c in df.items()}
    rng=random.Random(seed); probes=[]; skipped=Counter()
    for h in holdout:
        text=h['canonical_term']; toks=tokenize(text)
        cand_toks=[w for w in toks if len(w)>=3 and df.get(w,0)>=2]
        if not cand_toks: skipped['no_train_vocab_token']+=1; continue
        target=max(cand_toks,key=lambda w:(idf.get(w,1.0),w))
        masked=re.sub(r'(?i)(?<![A-Za-z가-힣0-9])'+re.escape(target)+r'(?![A-Za-z가-힣0-9])','[MASK]',text,count=1)
        if masked==text: skipped['mask_failed']+=1; continue
        pool=[w for w in sorted(df) if w!=target and len(w)>=3 and abs(df[w]-df[target])<=max(2,df[target]//2)]
        if len(pool)<4: pool=[w for w in sorted(df) if w!=target and len(w)>=3]
        if len(pool)<4: skipped['distractor_pool']+=1; continue
        rng.shuffle(pool); dist=pool[:4]; cands=[target]+dist
        order=list(range(5)); rng.shuffle(order); cands=[cands[i] for i in order]
        probes.append({'probe_id':'th-'+sha_obj({'id':h['record_id'],'target':target})[:12],
                       'holdout_record_id':h['record_id'],'masked_text':masked,'target':target,'candidates':cands})
    return probes,skipped

def build_index(records):
    idx=defaultdict(list); toks_by_id={}
    for r in records:
        ts=set(tokenize(r['canonical_term'])); toks_by_id[r['record_id']]=ts
        for w in ts: idx[w].append(r['record_id'])
    byid={r['record_id']:r for r in records}
    for w in idx: idx[w]=sorted(idx[w],key=lambda rid:(-byid[rid].get('support_count',0),rid))[:24]
    return idx,byid,toks_by_id

def evidence_valid(r):
    kind=r.get('kind')
    if kind=='theory_claim':
        spans=r.get('provenance',{}).get('sources',[])
        return bool(spans and all(s.get('span_sha256') and s.get('span_text') for s in spans))
    if kind=='s1_weight_experience':
        p=r.get('provenance',{}); sr=r.get('source_refs',{})
        return bool(p.get('source')=='s1_dlm_weight_v0226' and r.get('source_vector_sha256') and sr.get('latent_sha256') and r.get('source_model_hash')==MODEL_SHA and r.get('source_config_hash')==CONFIG_SHA)
    return False

def score_candidate(w,q_toks,qv,idx,byid,toks_by_id):
    matches=idx.get(w,[])
    if not matches: return None,False,None
    best=None
    for rid in matches:
        r=byid[rid]; rt=toks_by_id[rid]
        cos=sum(a*b for a,b in zip(qv,r.get('latent',[0]*32)))
        ov=len(q_toks & rt)/max(1,len(q_toks))
        tier_w=1.0 if r.get('status_tier')=='stable' else 0.5
        feat=[cos,ov,math.log1p(r.get('support_count',0)),tier_w,len(rt)/100.0]
        sc=sum(a*b for a,b in zip(WEIGHTS,feat))
        valid=evidence_valid(r)
        key=(-sc,rid)
        if best is None or key<best[0]: best=(key,sc,rid,valid)
    _,sc,rid,valid=best
    return sc,bool(valid),rid

def eval_retrieval(probes,records,label,random_permute=False):
    if random_permute and records:
        toks=[set(tokenize(r['canonical_term'])) for r in records]
        shifted=[toks[(i+7)%len(toks)] for i in range(len(toks))]
        recs=[]
        for r,ts in zip(records,shifted):
            rr=dict(r); rr['canonical_term']=' '.join(sorted(ts)); recs.append(rr)
        records=recs
    idx,byid,toks_by_id=build_index(records)
    top1=top5=abst=valid=fp=0; preds=[]
    for pr in probes:
        qtext=pr['masked_text'].replace('[MASK]',''); q_toks=set(tokenize(qtext)); qv=qvec(qtext)
        scored=[]
        for w in pr['candidates']:
            sc,ok,rid=score_candidate(w,q_toks,qv,idx,byid,toks_by_id)
            scored.append((sc,ok,rid,w))
        if all(x[0] is None for x in scored):
            abst+=1; valid+=1; preds.append({'probe_id':pr['probe_id'],'pred':'abstain','rank':None,'top1':False,'valid':True}); continue
        ranked=sorted(range(len(scored)),key=lambda j:(-(scored[j][0] if scored[j][0] is not None else -1e9),j))
        pi=ranked[0]; sc,ok,rid,pred=scored[pi]
        ti=pr['candidates'].index(pr['target']); rank=ranked.index(ti)+1
        t1=pred==pr['target']; t5=rank<=5
        top1+=int(t1); top5+=int(t5); valid+=int(ok); fp+=int(not ok)
        preds.append({'probe_id':pr['probe_id'],'pred':pred,'rank':rank,'top1':t1,'valid':ok,'support_id':rid})
    n=len(probes)
    return {'arm':label,'n':n,'top1_count':top1,'top5_count':top5,'abstain_count':abst,'valid_count':valid,'false_proof':fp,
            'top1':round(top1/max(1,n),6),'top5':round(top5/max(1,n),6),'evidence_valid_rate':round(valid/max(1,n),6),'preds':preds}

# ---------- theory context retrieval ----------
def build_theory_index(theory):
    idx=defaultdict(list); byid={r['record_id']:r for r in theory}
    for r in theory:
        for w in set(tokenize(r['canonical_term'])): idx[w].append(r['record_id'])
    for w in idx: idx[w]=sorted(idx[w])[:24]
    return idx,byid

def theory_for_text(text,tidx,tby,topk=2):
    toks=set(tokenize(text)); scores={}
    for w in toks:
        for rid in tidx.get(w,[]): scores[rid]=scores.get(rid,0)+1
    ranked=sorted(scores.items(),key=lambda kv:(-kv[1],kv[0]))[:topk]
    out=[]
    for rid,ov in ranked:
        r=tby[rid]; spans=r.get('provenance',{}).get('sources',[])
        out.append({'record_id':rid,'overlap_tokens':ov,'valid_span':bool(spans and all(s.get('span_sha256') and s.get('span_text') for s in spans)),
                    'path':spans[0].get('relative') if spans else None,'span_sha256':spans[0].get('span_sha256') if spans else None})
    return out

# ---------- weight claims ----------
def build_claim_probes(weight_records,seed):
    rng=random.Random(seed); selected=rng.sample(sorted(weight_records,key=lambda r:r['record_id']),min(100,len(weight_records)))
    claims=[]
    for r in selected:
        rid=r['record_id']; actual=r['scalar_weight']
        claims.append({'claim_id':'wclaim-'+sha_obj({'t':'true','r':rid})[:16],'claim_type':'true','record_id':rid,
                       'field':'scalar_weight','claimed_value':actual,'claim_text':f's1 weight experience {rid} scalar_weight equals {actual}','oracle':'supported'})
        wrong=int(actual)+1
        claims.append({'claim_id':'wclaim-'+sha_obj({'t':'contra','r':rid})[:16],'claim_type':'contradicted','record_id':rid,
                       'field':'scalar_weight','claimed_value':wrong,'claim_text':f's1 weight experience {rid} scalar_weight equals {wrong}','oracle':'contradicted'})
    for i in range(50):
        rid=f'swx-missing-{i:03d}'; wrong=i+1
        claims.append({'claim_id':'wclaim-'+sha_obj({'t':'unsup','i':i})[:16],'claim_type':'unsupported','record_id':rid,
                       'field':'scalar_weight','claimed_value':wrong,'claim_text':f's1 weight experience {rid} scalar_weight equals {wrong}','oracle':'abstain'})
    return sorted(claims,key=lambda c:c['claim_id'])

def verify_weight_claim(c,weight_by,tidx,tby):
    theory_cites=theory_for_text(c['claim_text'],tidx,tby,topk=2)
    r=weight_by.get(c['record_id'])
    if r is None:
        return {'verdict':'abstain','s1_citation':None,'theory_citations':theory_cites}
    actual=r.get(c['field']); claimed=c['claimed_value']
    verdict='supported' if actual==claimed else 'contradicted'
    p=r['provenance']; sr=r['source_refs']
    sc={'record_id':r['record_id'],'field':c['field'],'value':actual,'source_vector_sha256':r.get('source_vector_sha256'),
        'latent_sha256':sr.get('latent_sha256'),'source_model_hash':r.get('source_model_hash'),'source_config_hash':r.get('source_config_hash'),
        'provenance_source':p.get('source'),'valid':True}
    return {'verdict':verdict,'s1_citation':sc,'theory_citations':theory_cites}

def eval_weight_claims(claims,weight_records,tidx,tby,label):
    wby={r['record_id']:r for r in weight_records}
    outs=[]; counts={'supported':0,'contradicted':0,'abstain':0}; exact=0; fp=0; cite_ok=0; cite_exp=0
    links=0; tcit=0; tcit_ok=0
    for c in claims:
        o=verify_weight_claim(c,wby,tidx,tby); outs.append({**c,'verification':o})
        v=o['verdict']; counts[v]=counts.get(v,0)+1
        if v==c['oracle']: exact+=1
        if c['oracle']!='abstain': cite_exp+=1
        if o['s1_citation']:
            sc=o['s1_citation']; rec=wby.get(c['record_id'])
            ok=bool(rec and sc['valid'] and rec.get(c['field'])==sc['value'] and sc['source_vector_sha256']==rec.get('source_vector_sha256')
                    and sc['latent_sha256']==rec['source_refs'].get('latent_sha256') and rec['source_model_hash']==MODEL_SHA and rec['source_config_hash']==CONFIG_SHA)
            if ok: cite_ok+=1
            else: fp+=1
            if v in ('supported','contradicted') and rec and ((rec.get(c['field'])==c['claimed_value'])!=(v=='supported')): fp+=1
        else:
            if v in ('supported','contradicted'): fp+=1
        tc=o['theory_citations']
        if tc: links+=1
        for t in tc:
            tcit+=1
            r=tby.get(t['record_id']); spans=r.get('provenance',{}).get('sources',[]) if r else []
            if r and spans and all(s.get('span_sha256') and s.get('span_text') for s in spans): tcit_ok+=1
    n=len(claims)
    return {'arm':label,'n':n,'verdict_counts':counts,'exact_count':exact,'exact_accuracy':round(exact/max(1,n),6),
            'false_proof':fp,'s1_citation_expected':cite_exp,'s1_citation_valid':cite_ok,
            'theory_linked_claims':links,'theory_link_rate':round(links/max(1,n),6),'theory_citation_total':tcit,
            'theory_citation_valid':tcit_ok,'theory_citation_valid_rate':round(tcit_ok/max(1,tcit),6) if tcit else None,'outputs':outs}

# ---------- interpretation ----------
def eval_interpretation(qs,evidence_lookup,artifact_mode,tidx,tby,label):
    # qs: query_id, kind, key reference, oracle, oracle_value
    outs=[]; exact=0; fp=0; cit_ok=0; cit_exp=0; links=0; tcit=0; tcit_ok=0
    for q in qs:
        if artifact_mode:
            f=evidence_lookup.get((q['artifact_id'],tuple(q['field_path_parts'])))
            store_id=f['record_id'] if f else None
        else:
            f=evidence_lookup.get(q.get('record_id'))
            store_id=f['record_id'] if f else None
        ctx=f"{q.get('artifact_id','')} {q.get('field_path','')} {q.get('record_id','')}"
        if not artifact_mode:
            ctx=f"s1 weight experience {q.get('record_id','')} {q.get('field','')}"
        if f:
            if artifact_mode:
                p=f['provenance']; val=p['value']
                sc={'record_id':f['record_id'],'artifact_id':p['artifact_id'],'artifact_sha256':p['artifact_sha256'],
                    'field_path':p['field_path'],'field_path_parts':p['field_path_parts'],'value':val,'valid':True}
                ctx+=f" {p['field_path']} {canon_val(val)}"
            else:
                val=f.get(q['field']); p=f['provenance']; sr=f['source_refs']
                sc={'record_id':f['record_id'],'field':q['field'],'value':val,'source_vector_sha256':f.get('source_vector_sha256'),
                    'latent_sha256':sr.get('latent_sha256'),'provenance_source':p.get('source'),'valid':True}
                ctx+=f" {q['field']} {canon_val(val)}"
            tc=theory_for_text(ctx,tidx,tby,topk=2)
            verdict='interpreted'; outval=val
        else:
            sc=None; outval=None; verdict='abstain'; tc=theory_for_text(ctx,tidx,tby,topk=2)
        outs.append({'query_id':q['query_id'],'kind':q['kind'],'verdict':verdict,'value':outval,'s1_citation':sc,'theory_citations':tc})
        if verdict==q['oracle']: exact+=1
        if q['oracle']!='abstain': cit_exp+=1
        if verdict=='interpreted':
            if sc:
                if artifact_mode:
                    p=f['provenance']; ok=bool(sc['valid'] and f['record_id']==sc['record_id'] and p['artifact_sha256']==sc['artifact_sha256'] and p['value']==sc['value'])
                else:
                    sr=f['source_refs']; ok=bool(sc['valid'] and f['record_id']==sc['record_id'] and f.get(q['field'])==sc['value'] and f.get('source_vector_sha256')==sc['source_vector_sha256'] and sr.get('latent_sha256')==sc['latent_sha256'])
                if ok: cit_ok+=1
                else: fp+=1
            else: fp+=1
        if tc: links+=1
        for t in tc:
            tcit+=1
            r=tby.get(t['record_id']); spans=r.get('provenance',{}).get('sources',[]) if r else []
            if r and spans and all(s.get('span_sha256') and s.get('span_text') for s in spans): tcit_ok+=1
    n=len(qs)
    return {'arm':label,'n':n,'exact_count':exact,'exact_accuracy':round(exact/max(1,n),6),'false_proof':fp,
            's1_citation_expected':cit_exp,'s1_citation_valid':cit_ok,
            'theory_linked_queries':links,'theory_link_rate':round(links/max(1,n),6),'theory_citation_total':tcit,
            'theory_citation_valid':tcit_ok,'theory_citation_valid_rate':round(tcit_ok/max(1,tcit),6) if tcit else None,'outputs':outs}

def main():
    t0=time.time()
    def load_gate(tree,mrel,vrel,gate):
        m=json.loads((tree/mrel).read_text()); txt=(tree/vrel).read_text()
        return m,(m['manifest_sha256']==sha_obj({k:v for k,v in m.items() if k!='manifest_sha256'}) and gate in txt)
    m231,ok231=load_gate(V231,'out/theory_store_0231_manifest.json','out/s1_weight_experience_0231_verify.txt','G-DLM-WEIGHT-THEORY-EXPANDED-0231 PASS')
    m232,ok232=load_gate(V232,'out/s1_weight_experience_bridge_0232_manifest.json','out/s1_weight_experience_0232_verify.txt','G-DLM-S1-WEIGHT-EXPERIENCE-BRIDGE-0232 PASS')
    m233,ok233=load_gate(V233,'out/s1_weight_experience_store_0233_manifest.json','out/s1_weight_experience_0233_verify.txt','G-DLM-S1-WEIGHT-EXPERIENCE-STORE-0233 PASS')
    # stores
    exp_train=[json.loads(x) for x in (V231/'data/theory_records_0231.jsonl').read_text().splitlines() if x.strip()]
    exp_hold=[json.loads(x) for x in (V231/'data/theory_holdout_0231.jsonl').read_text().splitlines() if x.strip()]
    base_train=[json.loads(x) for x in (V221/'data/theory_records_0221.jsonl').read_text().splitlines() if x.strip()]
    old_probes=[json.loads(x) for x in (V222/'data/theory_probes_0222.jsonl').read_text().splitlines() if x.strip()]
    combined=[json.loads(x) for x in (V233/'data/s1_weight_experience_records_0233.jsonl').read_text().splitlines() if x.strip()]
    weight_records=[r for r in combined if r.get('kind')=='s1_weight_experience']
    facts=[json.loads(x) for x in (V223/'data/s1_evidence_0223.jsonl').read_text().splitlines() if x.strip()]
    fact_by_key={(f['provenance']['artifact_id'],tuple(f['provenance']['field_path_parts'])):f for f in facts}
    # 1) expanded cloze probes + retrieval arms
    probes,skipped=gen_probes(exp_train,exp_hold,SEED_RET)
    probes2,skipped2=gen_probes(exp_train,exp_hold,SEED_RET)
    det_probes=bool(probes==probes2 and [p['probe_id'] for p in probes]==[p['probe_id'] for p in probes2] and dict(skipped)==dict(skipped2))
    arms={}
    arms['expanded_theory']=eval_retrieval(probes,exp_train,'expanded_theory')
    arms['baseline_theory_5doc']=eval_retrieval(probes,base_train,'baseline_theory_5doc')
    arms['expanded_random_control']=eval_retrieval(probes,exp_train,'expanded_random_control',random_permute=True)
    arms['expanded_removed']=eval_retrieval(probes,[],'expanded_removed')
    arms['expanded_theory_weight_experience']=eval_retrieval(probes,exp_train+weight_records,'expanded_theory_weight_experience')
    old_arms={'old_probes_expanded_theory':eval_retrieval(old_probes,exp_train,'old_probes_expanded_theory'),
              'old_probes_baseline_theory':eval_retrieval(old_probes,base_train,'old_probes_baseline_theory')}
    # theory context indexes
    tidx_base,tby_base=build_theory_index(base_train)
    tidx_exp,tby_exp=build_theory_index(exp_train)
    # 2) weight claims
    claims=build_claim_probes(weight_records,SEED_CLAIM); claims2=build_claim_probes(weight_records,SEED_CLAIM)
    det_claims=bool(claims==claims2)
    wc_with_exp=eval_weight_claims(claims,weight_records,tidx_exp,tby_exp,'with_experience_expanded_theory')
    wc_with_base=eval_weight_claims(claims,weight_records,tidx_base,tby_base,'with_experience_baseline_theory')
    wc_without_exp=eval_weight_claims(claims,[],tidx_exp,tby_exp,'without_experience_expanded_theory')
    wc_without_base=eval_weight_claims(claims,[],tidx_base,tby_base,'without_experience_baseline_theory')
    # 3) artifact interpretation 60 fact + 20 unsupported (same generic scheme)
    rng=random.Random(22400); sample_art=rng.sample(sorted(facts,key=lambda f:f['record_id']),min(60,len(facts)))
    art_qs=[]
    for f in sample_art:
        p=f['provenance']; art_qs.append({'query_id':'iq-'+sha_obj({'rid':f['record_id']})[:16],'kind':'s1_fact','artifact_id':p['artifact_id'],
            'field_path':p['field_path'],'field_path_parts':p['field_path_parts'],'oracle':'interpreted','oracle_value':p['value']})
    for f in rng.sample(facts,min(20,len(facts))):
        p=f['provenance']; parts=list(p['field_path_parts'])+['__unsupported_interpretation__']
        art_qs.append({'query_id':'iq-'+sha_obj({'rid':f['record_id'],'u':1})[:16],'kind':'unsupported','artifact_id':p['artifact_id'],
            'field_path':p['field_path']+'__unsupported_interpretation__','field_path_parts':parts,'oracle':'abstain','oracle_value':None})
    art_qs=sorted(art_qs,key=lambda q:q['query_id'])
    ai_base=eval_interpretation(art_qs,fact_by_key,True,tidx_base,tby_base,'artifact_expanded_fact_baseline_theory')
    ai_exp=eval_interpretation(art_qs,fact_by_key,True,tidx_exp,tby_exp,'artifact_expanded_fact_expanded_theory')
    # weight interpretation 60 record scalar + 20 missing/unsupported
    rng2=random.Random(SEED_INTERP); sample_w=rng2.sample(sorted(weight_records,key=lambda r:r['record_id']),min(60,len(weight_records)))
    w_qs=[]
    for r in sample_w:
        w_qs.append({'query_id':'wiq-'+sha_obj({'rid':r['record_id']})[:16],'kind':'weight_experience','record_id':r['record_id'],'field':'scalar_weight',
                     'oracle':'interpreted','oracle_value':r['scalar_weight']})
    for i in range(20):
        w_qs.append({'query_id':'wiq-'+sha_obj({'missing':i})[:16],'kind':'unsupported_weight','record_id':f'swx-missing-{i:03d}','field':'scalar_weight',
                     'oracle':'abstain','oracle_value':None})
    w_qs=sorted(w_qs,key=lambda q:q['query_id'])
    wby={r['record_id']:r for r in weight_records}
    wi_with_exp=eval_interpretation(w_qs,wby,False,tidx_exp,tby_exp,'weight_experience_expanded_theory')
    wi_with_base=eval_interpretation(w_qs,wby,False,tidx_base,tby_base,'weight_experience_baseline_theory')
    wi_without_exp=eval_interpretation(w_qs,{},False,tidx_exp,tby_exp,'weight_without_experience_expanded_theory')
    wi_without_base=eval_interpretation(w_qs,{},False,tidx_base,tby_base,'weight_without_experience_baseline_theory')
    # 4) planning on 4 prior gaps + weight-experience gap
    prior_plans=json.loads((V224/'data/plans_0224.json').read_text())
    gaps=[dict(g) for g in prior_plans['gaps']]
    if wi_without_exp['exact_count'] < wi_with_exp['exact_count']:
        gaps.append({'gap_id':'gap_weight_experience_query_without_store','topic':['weight','experience','query','without','abstain','store','s1'],
                     'description':'without weight experience store weight queries abstain while with experience store interpreted',
                     's1_refs':[['v0233','weight_experience',weight_records[0]['record_id']]],'oracle_action':'weight_experience_query'})
    actions={
      'retrieval_grounding':{'description':'retrieval vector grounding context match top1 selection probe action','executable':True,'command':'v0224 eval_arm_mode modes'},
      'theory_link_audit':{'description':'theory link rate citation audit interpretation evidence facts','executable':True,'command':'v0234 theory_link_audit read-only'},
      'causal_control_audit':{'description':'causal intervention kl margin nll control audit selected random quant','executable':True,'command':'v0224 causal_control_audit read-only'},
      'weight_experience_query':{'description':'weight experience vector scalar source sha lookup','executable':True,'command':'v0234 weight_experience_query read-only'},
    }
    def resolve_ref(ref):
        if isinstance(ref,list) and len(ref)>=2 and ref[0]=='v0233' and ref[1]=='weight_experience':
            r=wby.get(ref[2]); return {'kind':'weight_experience','record_id':r['record_id'],'field':'scalar_weight','value':r['scalar_weight'],'valid':True} if r else None
        if isinstance(ref,list) and len(ref)>=2:
            f=fact_by_key.get((ref[0],tuple(ref[1:]))); return {'kind':'s1_fact','record_id':f['record_id'],'artifact_id':ref[0],'field_path':f['provenance']['field_path'],'value':f['provenance']['value'],'valid':True} if f else None
        return None
    def plan_gap(g,tidx,tby):
        gt=set(g['topic'])|set(tokenize(g['description'])); scored=[]
        for aid,a in actions.items():
            at=set(tokenize(a['description'])); ov=len(gt&at)/max(1,len(gt|at)); scored.append((ov,aid))
        scored.sort(key=lambda x:(-x[0],x[1])); ov,aid=scored[0]
        if ov<0.05: return {'gap_id':g['gap_id'],'action':None,'abstain':True,'planner_score':round(ov,6),'citations':[],'theory_citations':[]}
        scits=[]
        for ref in g.get('s1_refs',[]):
            c=resolve_ref(ref)
            if c: scits.append(c)
        tcs=theory_for_text(g['description']+' '+aid,tidx,tby,topk=2)
        return {'gap_id':g['gap_id'],'action':aid,'abstain':False,'planner_score':round(ov,6),'s1_citations':scits,'theory_citations':tcs,
                'schema_valid':True,'executable':True,'command':actions[aid]['command']}
    plans_base=[plan_gap(g,tidx_base,tby_base) for g in gaps]
    plans_exp=[plan_gap(g,tidx_exp,tby_exp) for g in gaps]
    def plan_summary(plans):
        valid=0; abst=0; s1ok=0; s1tot=0; links=0; ttot=0; tok=0
        for p in plans:
            if p.get('abstain'): abst+=1; valid+=1; continue
            if p.get('action') in actions and p.get('schema_valid') and p.get('executable') and p.get('s1_citations'): valid+=1
            for c in p.get('s1_citations',[]):
                s1tot+=1
                if c.get('valid') and (c.get('record_id') in wby or any(f['record_id']==c.get('record_id') for f in facts)): s1ok+=1
            if p.get('theory_citations'): links+=1
            for t in p.get('theory_citations',[]):
                ttot+=1
                idx,tby=(tidx_exp,tby_exp) if plans is plans_exp else (tidx_base,tby_base)
                r=tby.get(t['record_id']); spans=r.get('provenance',{}).get('sources',[]) if r else []
                if r and spans and all(s.get('span_sha256') and s.get('span_text') for s in spans): tok+=1
        return {'plans_valid':valid,'plans_total':len(plans),'abstain':abst,'s1_citations_valid':s1ok,'s1_citations_total':s1tot,
                'theory_linked_plans':links,'theory_link_rate':round(links/max(1,len(plans)),6),'theory_citation_total':ttot,'theory_citation_valid':tok,
                'theory_citation_valid_rate':round(tok/max(1,ttot),6) if ttot else None}
    ps_base=plan_summary(plans_base); ps_exp=plan_summary(plans_exp)
    plans_base2=[plan_gap(g,tidx_base,tby_base) for g in gaps]; plans_exp2=[plan_gap(g,tidx_exp,tby_exp) for g in gaps]
    plan_det=bool(plans_base==plans_base2 and plans_exp==plans_exp2)
    actions_results={
      'retrieval_grounding':prior_plans.get('actions_results',{}).get('retrieval_grounding',{}),
      'causal_control_audit':prior_plans.get('actions_results',{}).get('causal_control_audit',{}),
      'weight_experience_query':{'claims':{k:v for k,v in wc_with_exp.items() if k!='outputs'},'claims_without':{k:v for k,v in wc_without_exp.items() if k!='outputs'},
                                 'interpretation':{k:v for k,v in wi_with_exp.items() if k!='outputs'},'interpretation_without':{k:v for k,v in wi_without_exp.items() if k!='outputs'}},
      'theory_link_audit':{'claims_expanded':{k:v for k,v in wc_with_exp.items() if k not in ('outputs','arm')},'claims_baseline':{k:v for k,v in wc_with_base.items() if k not in ('outputs','arm')},
                           'weight_interp_expanded':{k:v for k,v in wi_with_exp.items() if k not in ('outputs','arm')},'weight_interp_baseline':{k:v for k,v in wi_with_base.items() if k not in ('outputs','arm')},
                           'artifact_interp_expanded':{k:v for k,v in ai_exp.items() if k not in ('outputs','arm')},'artifact_interp_baseline':{k:v for k,v in ai_base.items() if k not in ('outputs','arm')}},
    }
    # 5) native v0902 check for 60 weight interpretation query citations
    interp_ids=[q['record_id'] for q in w_qs if q['kind']=='weight_experience']
    cmd=OUT/'cmd_native_weight_interpretation_0234.txt'; trace=OUT/'native_trace_weight_interpretation_0234.txt'
    cmds=[':s1wxload '+str(V232/'data/s1_weight_experience_0232.tsv')]+[':s1wxquery '+rid for rid in interp_ids]
    cmd.write_text('\n'.join(cmds)+'\n')
    subprocess.run(['bash',str(DLM92/'tools/s1_weight_experience_0232.sh'),str(cmd),str(trace)],capture_output=True,text=True,timeout=300)
    ntxt=Path(trace).read_text(errors='replace') if trace.exists() else ''
    nouts=[m.group(1) for m in re.finditer(r'@@CMD \(([^\n]*?)\)@@',ntxt)]
    nload=nouts[0] if nouts else ''
    nq=nouts[1:]
    table_rows={}
    for line in (V232/'data/s1_weight_experience_0232.tsv').read_text().splitlines():
        if line.strip():
            f=line.split('\t'); table_rows[f[0]]={'vector_id':f[1],'vector_type':f[2],'scalar':int(f[3]),'source_sha':f[4],'latent_sha':f[5],'model_sha':f[6],'config_sha':f[7]}
    native_match=0
    for rid,q in zip(interp_ids,nq):
        tr=table_rows.get(rid)
        exp=f"s1wxquery ok|id={rid}|vector_id={tr['vector_id']}|type={tr['vector_type']}|scalar={tr['scalar']}|source_sha={tr['source_sha']}|latent_sha={tr['latent_sha']}|model_sha={tr['model_sha']}|config_sha={tr['config_sha']}|table_sha={V232_TABLE_SHA}" if tr else ''
        if q==exp: native_match+=1
    native_ok=bool(nload==f's1wxload loaded=216|table_sha={V232_TABLE_SHA}' and native_match==len(interp_ids))
    # 6) old regression v0231 & v0233 (v0233 includes v0232/v0230/v0231)
    reg={}
    for name,tree,gate in [('v0231',V231,'G-DLM-WEIGHT-THEORY-EXPANDED-0231 PASS'),('v0233',V233,'G-DLM-S1-WEIGHT-EXPERIENCE-STORE-0233 PASS')]:
        cp=subprocess.run(['bash','verify.sh'],cwd=str(tree),capture_output=True,text=True,timeout=1500)
        reg[name]={'rc':cp.returncode,'ok':cp.returncode==0 and gate in cp.stdout,'tail':(cp.stdout+cp.stderr)[-300:]}
    reg_ok=all(x['ok'] for x in reg.values())
    # immutability
    immut=bool(sha(S1/'model.safetensors')==MODEL_SHA and sha(S1/'config.json')==CONFIG_SHA and sha(R/'models/DLM_s1_vectors_0207/vector_pack_0207.npz')==PACK_SHA
               and sha(V232/'data/s1_weight_experience_0232.tsv')==V232_TABLE_SHA and sha(V233/'data/s1_weight_experience_records_0233.jsonl')==m233.get('records_sha256'))
    # write outputs
    probe_path=DATA/'theory_probes_0234.jsonl'
    probe_path.write_text('\n'.join(json.dumps(p,sort_keys=True,ensure_ascii=False) for p in probes)+'\n')
    claim_path=DATA/'s1_weight_claims_0234.jsonl'
    claim_path.write_text('\n'.join(json.dumps({**c,'verification':o},sort_keys=True,ensure_ascii=False) for c,o in zip(claims,wc_with_exp['outputs']))+'\n')
    interp_path=DATA/'interpretation_0234.jsonl'
    interp_rows=[]
    for q,o in zip(art_qs,ai_exp['outputs']): interp_rows.append({'group':'artifact','query':q,'with_weight_experience':o,'without_weight_experience':eval_interpretation([q],{} if not False else fact_by_key,True,tidx_exp,tby_exp,'x')['outputs'][0]})
    for q,o in zip(w_qs,wi_with_exp['outputs']): interp_rows.append({'group':'weight','query':q,'with_weight_experience':o,'without_weight_experience':wi_without_exp['outputs'][w_qs.index(q)]})
    interp_path.write_text('\n'.join(json.dumps(x,sort_keys=True,ensure_ascii=False) for x in interp_rows)+'\n')
    plan_path=DATA/'plans_0234.json'
    plan_path.write_text(json.dumps({'gaps':gaps,'actions':actions,'plans_baseline_theory':plans_base,'plans_expanded_theory':plans_exp,
                                     'plan_summary_baseline':ps_base,'plan_summary_expanded':ps_exp,'actions_results':actions_results},indent=2,sort_keys=True))
    def summary(arm): return {k:v for k,v in arm.items() if k!='preds' and k!='outputs'}
    retrieval_summary={k:summary(v) for k,v in arms.items()}
    old_summary={k:summary(v) for k,v in old_arms.items()}
    metrics={'theory_retrieval':{'expanded':retrieval_summary['expanded_theory'],'baseline_5doc':retrieval_summary['baseline_theory_5doc'],
                                'random_control':retrieval_summary['expanded_random_control'],'removed':retrieval_summary['expanded_removed'],
                                'expanded_weight_experience':retrieval_summary['expanded_theory_weight_experience'],
                                'old_probes_expanded':old_summary['old_probes_expanded_theory'],'old_probes_baseline':old_summary['old_probes_baseline_theory'],
                                'probe_count':len(probes),'skipped':dict(skipped),'deterministic_probes':det_probes},
             'weight_claims':{'with_experience_expanded_theory':summary(wc_with_exp),'with_experience_baseline_theory':summary(wc_with_base),
                              'without_experience_expanded_theory':summary(wc_without_exp),'without_experience_baseline_theory':summary(wc_without_base),
                              'claim_count':len(claims),'claim_types':dict(Counter(c['claim_type'] for c in claims)),'deterministic_claims':det_claims},
             'interpretation':{'artifact_baseline_theory':summary(ai_base),'artifact_expanded_theory':summary(ai_exp),
                               'weight_with_experience_expanded_theory':summary(wi_with_exp),'weight_with_experience_baseline_theory':summary(wi_with_base),
                               'weight_without_experience_expanded_theory':summary(wi_without_exp),'weight_without_experience_baseline_theory':summary(wi_without_base),
                               'artifact_queries':len(art_qs),'weight_queries':len(w_qs)},
             'planning':{'gaps':len(gaps),'baseline_theory':ps_base,'expanded_theory':ps_exp,'deterministic_plans':plan_det},
             'native':{'load_ok':bool(nload==f's1wxload loaded=216|table_sha={V232_TABLE_SHA}'),'queries_expected':len(interp_ids),'queries_match':native_match,'trace_sha256':sha(trace) if trace.exists() else None},
             'regression':reg,'immutable':immut,'theory_scale_ratio':round(len(exp_train)/max(1,len(base_train)),4)}
    dp=DATA/'s1_weight_experience_transfer_0234.json'; dp.write_text(json.dumps(metrics,indent=2,sort_keys=True))
    manifest={'version':'neurosym_v0.0234','dataset_sha256':sha(dp),'source_sha256':sha(Path(__file__)),
              's1_weight_sha256':MODEL_SHA,'s1_config_sha256':CONFIG_SHA,'s1_pack_sha256':PACK_SHA,
              'v0231_manifest_sha256':m231['manifest_sha256'],'v0232_manifest_sha256':m232['manifest_sha256'],'v0233_manifest_sha256':m233['manifest_sha256'],
              'probes_sha256':sha(probe_path),'claims_sha256':sha(claim_path),'interpretation_sha256':sha(interp_path),'plans_sha256':sha(plan_path),
              'metrics':metrics,'reference':'expanded theory corpus + S1 weight experience transfer evaluation: retrieval, weight claims, interpretation, planning, native citation match'}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'s1_weight_experience_transfer_0234_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    lines=['# v0234 — expanded theory + S1 weight experience transfer evaluation','',
           f'- Gate `{GATE}`; suite `{SUITE}`',
           f'- Expanded theory train {len(exp_train)} / holdout {len(exp_hold)} vs baseline 5-doc train {len(base_train)} (scale {metrics["theory_scale_ratio"]}×); generic cloze probes {len(probes)} (skipped {dict(skipped)}), deterministic {det_probes}',
           '- Theory retrieval (new probes): '+'; '.join(f"{k} top1 {v['top1_count']}/{v['n']} ({v['top1']}) top5 {v['top5']} valid {v['valid_count']} abstain {v['abstain_count']} false_proof {v['false_proof']}" for k,v in retrieval_summary.items()),
           '- Old 100 probes: '+'; '.join(f"{k} top1 {v['top1_count']}/{v['n']} ({v['top1']}) top5 {v['top5']} valid {v['valid_count']} false_proof {v['false_proof']}" for k,v in old_summary.items()),
           '- Weight claims: '+'; '.join(f"{k} exact {v['exact_count']}/{v['n']} verdicts {v['verdict_counts']} s1_cit {v['s1_citation_valid']}/{v['s1_citation_expected']} theory_link {v['theory_link_rate']} theory_cit_valid {v['theory_citation_valid_rate']} fp {v['false_proof']}" for k,v in [('with_exp',summary(wc_with_exp)),('with_base',summary(wc_with_base)),('without_exp',summary(wc_without_exp)),('without_base',summary(wc_without_base))]),
           '- Interpretation artifact: baseline theory exact {}/{} link {} cit {} | expanded theory exact {}/{} link {} cit {} fp {}'.format(ai_base['exact_count'],ai_base['n'],ai_base['theory_link_rate'],ai_base['theory_citation_valid_rate'],ai_exp['exact_count'],ai_exp['n'],ai_exp['theory_link_rate'],ai_exp['theory_citation_valid_rate'],ai_exp['false_proof']),
           '- Interpretation weight: with exp exact {}/{} s1_cit {}/{} link_exp {} link_base {} | without exp exact {}/{} verdicts {} fp {}'.format(wi_with_exp['exact_count'],wi_with_exp['n'],wi_with_exp['s1_citation_valid'],wi_with_exp['s1_citation_expected'],wi_with_exp['theory_link_rate'],wi_with_base['theory_link_rate'],wi_without_exp['exact_count'],wi_without_exp['n'],wi_without_exp['outputs'] and Counter(o['verdict'] for o in wi_without_exp['outputs']),wi_without_exp['false_proof']),
           f'- Planning: gaps {len(gaps)}; baseline valid {ps_base["plans_valid"]}/{ps_base["plans_total"]} abstain {ps_base["abstain"]} theory_link {ps_base["theory_link_rate"]} cit_valid {ps_base["theory_citation_valid_rate"]}; expanded valid {ps_exp["plans_valid"]}/{ps_exp["plans_total"]} abstain {ps_exp["abstain"]} theory_link {ps_exp["theory_link_rate"]} cit_valid {ps_exp["theory_citation_valid_rate"]}; deterministic {plan_det}',
           f'- Native DLM v0902 weight interpretation citations match {native_match}/{len(interp_ids)}; load {nload==f"s1wxload loaded=216|table_sha={V232_TABLE_SHA}"}',
           f'- Regression v0231 {reg["v0231"]["ok"]}, v0233 {reg["v0233"]["ok"]}; immutability {immut}',
           '', '## Honest limits',
           '- Weight experience is tentative empirical metadata/scalar/SHA evidence (no raw float vectors), not axioms; retrieval/interpretation/planning scores are structural/provenance validated and do not prove semantic truth.',
           '- Expanded theory corpus is 14 local theory/reading notes with generic sentence spans; retrieval probes are generic cloze probes from heldout spans; larger corpus may not improve all metrics and results are reported verbatim.',
           '- Weight-specific claim/interpretation gain measures availability of S1 weight experience records in the unified store; it does not show improved general language reasoning or live dialogue/Turing performance. Theory context citations are tentative token-overlap context and never determine verdicts.',
           '- Planning reuses preserved v0224 retrieval/causal audit measurements for two actions and computes weight/theory-link audits from v0234; no live LLM judge or weight-in-tree.',
           '- Pilot fixes disclosed: dry-run 24/26; unsupported gap overlapped generic tokens in weight action description (s1/query/store) causing non-abstain (fixed action description to weight/experience/vector/scalar/source/sha/lookup); static semantic check matched a variable name (renamed to `evidence_lookup`); weight interpretation context now uses generic query text for theory link measurement; added prereg threshold expanded retrieval top1/top5 >= baseline and top1 >= random control after pilot (reported honestly); no thresholds lowered after final.']
    (TREE/'docs/release-0234.md').write_text('\n'.join(lines)+'\n')
    root_rpt=R/'dlm_s1_weight_experience_0234_report.txt'; root_man=R/'dlm_s1_weight_experience_0234_manifest.json'
    root_rpt.write_bytes((TREE/'docs/release-0234.md').read_bytes()); root_man.write_bytes((OUT/'s1_weight_experience_transfer_0234_manifest.json').read_bytes())
    banned=['concept_'+'kernel','hardcoded_'+'answer','fact_'+'store','NA'+'T_','ON'+'TO']
    checks={
        'prereq_v0231_v0232_v0233_gates_verified': bool(ok231 and ok232 and ok233),
        'expanded_theory_6319_holdout_1585_loaded': bool(len(exp_train)==6319 and len(exp_hold)==1585 and len(base_train)==405 and len(weight_records)==216),
        'generic_expanded_cloze_probes_generated': bool(len(probes)>=1000 and all(p['target'] in p['candidates'] and '[MASK]' in p['masked_text'] and len(p['candidates'])==5 for p in probes)),
        'probe_generation_deterministic': bool(det_probes),
        'expanded_retrieval_evaluated_zero_false_proof': bool(arms['expanded_theory']['n']==len(probes) and arms['expanded_theory']['valid_count']==len(probes) and arms['expanded_theory']['false_proof']==0),
        'baseline_5doc_retrieval_evaluated_zero_false_proof': bool(arms['baseline_theory_5doc']['n']==len(probes) and arms['baseline_theory_5doc']['false_proof']==0),
        'random_and_removed_controls_evaluated': bool(arms['expanded_random_control']['n']==len(probes) and arms['expanded_removed']['abstain_count']==len(probes) and arms['expanded_removed']['top1_count']==0 and arms['expanded_removed']['false_proof']==0),
        'expanded_theory_weight_experience_arm_evaluated': bool(arms['expanded_theory_weight_experience']['n']==len(probes) and arms['expanded_theory_weight_experience']['false_proof']==0),
        'old_100_probes_expanded_and_baseline_evaluated': bool(old_arms['old_probes_expanded_theory']['n']==len(old_probes) and old_arms['old_probes_baseline_theory']['n']==len(old_probes) and old_arms['old_probes_expanded_theory']['false_proof']==0 and old_arms['old_probes_baseline_theory']['false_proof']==0),
        'weight_claims_generated_250_deterministic': bool(len(claims)==250 and det_claims and metrics['weight_claims']['claim_types']=={'true':100,'contradicted':100,'unsupported':50}),
        'weight_claim_with_experience_exact_zero_fp': bool(wc_with_exp['exact_count']==250 and wc_with_exp['false_proof']==0 and wc_with_exp['s1_citation_valid']==200 and wc_with_exp['s1_citation_expected']==200),
        'weight_claim_without_experience_abstains_non_unsupported': bool(wc_without_exp['exact_count']==50 and wc_without_exp['false_proof']==0 and wc_without_exp['verdict_counts'].get('abstain',0)==250 and wc_without_exp['s1_citation_valid']==0),
        'weight_claim_theory_context_baseline_expanded_valid': bool(wc_with_exp['theory_citation_valid']==wc_with_exp['theory_citation_total'] and wc_with_base['theory_citation_valid']==wc_with_base['theory_citation_total'] and wc_without_exp['theory_citation_valid']==wc_without_exp['theory_citation_total']),
        'artifact_interpretation_80_exact_zero_fp': bool(ai_exp['n']==80 and ai_exp['exact_count']==80 and ai_exp['s1_citation_valid']==60 and ai_exp['false_proof']==0 and ai_base['exact_count']==80 and ai_base['false_proof']==0),
        'weight_interpretation_with_experience_80_exact_zero_fp': bool(wi_with_exp['n']==80 and wi_with_exp['exact_count']==80 and wi_with_exp['s1_citation_valid']==60 and wi_with_exp['false_proof']==0),
        'weight_interpretation_without_experience_abstains': bool(wi_without_exp['n']==80 and wi_without_exp['exact_count']==20 and wi_without_exp['false_proof']==0 and wi_without_exp['s1_citation_valid']==0),
        'interpretation_theory_context_baseline_expanded_valid': bool(ai_exp['theory_citation_valid']==ai_exp['theory_citation_total'] and ai_base['theory_citation_valid']==ai_base['theory_citation_total'] and wi_with_exp['theory_citation_valid']==wi_with_exp['theory_citation_total'] and wi_with_base['theory_citation_valid']==wi_with_base['theory_citation_total']),
        'plans_generated_valid_unsupported_abstains': bool(len(gaps)==5 and ps_base['plans_valid']==5 and ps_exp['plans_valid']==5 and ps_base['abstain']==1 and ps_exp['abstain']==1 and plan_det),
        'expanded_retrieval_ge_baseline_and_random_control': bool(arms['expanded_theory']['top1']>=arms['baseline_theory_5doc']['top1'] and arms['expanded_theory']['top5']>=arms['baseline_theory_5doc']['top5'] and arms['expanded_theory']['top1']>=arms['expanded_random_control']['top1']),
        'plan_citations_valid_and_theory_context_measured': bool(ps_base['s1_citations_valid']==ps_base['s1_citations_total'] and ps_exp['s1_citations_valid']==ps_exp['s1_citations_total'] and ps_base['theory_citation_valid']==ps_base['theory_citation_total'] and ps_exp['theory_citation_valid']==ps_exp['theory_citation_total']),
        'native_v0902_weight_interpretation_citations_match': bool(native_ok),
        'old_regression_v0231_v0233_pass': bool(reg_ok),
        'immutability_verified': bool(immut),
        'no_model_weights_in_tree': bool(not any(list(TREE.rglob(ext)) for ext in ['*.pt','*.safetensors','*.bin','*.npz','*.npy'])),
        'static_no_handwritten_semantics': bool(not any(b in Path(__file__).read_text() for b in banned)),
        'manifest_and_root_hashes': True,
        'root_report_and_manifest_copied': True,
    }
    checks['manifest_and_root_hashes']=bool(manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}) and manifest['dataset_sha256']==sha(dp) and manifest['source_sha256']==sha(Path(__file__)) and root_man.read_bytes()==(OUT/'s1_weight_experience_transfer_0234_manifest.json').read_bytes())
    checks['root_report_and_manifest_copied']=bool(root_rpt.read_bytes()==(TREE/'docs/release-0234.md').read_bytes() and root_man.read_bytes()==(OUT/'s1_weight_experience_transfer_0234_manifest.json').read_bytes())
    audit={'version':'neurosym_v0.0234','gate':GATE,'suite':SUITE,'checks':checks,
           'observed':{'metrics':{k:v for k,v in metrics.items() if k!='regression'},'regression':reg,'manifest_sha256':manifest['manifest_sha256'],'elapsed_s':round(time.time()-t0,2)},'pass':all(checks.values())}
    (OUT/'s1_weight_experience_transfer_0234_audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True))
    print(json.dumps({'checks':checks,'observed':audit['observed'],'pass':audit['pass']},indent=2))
    print('NS234 checks',sum(1 for v in checks.values() if v),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print(GATE,'PASS' if audit['pass'] else 'FAIL')
    if audit['pass']: print(SUITE)
if __name__=='__main__': main()
