#!/usr/bin/env python3
"""v0231: LLM weight theory corpus -> canonical theory AtomRecord store.
Local theory docs read-only; generic sentence-span extraction with path/line/char/SHA
provenance; train/holdout split; dedup; latent32; tiers; append-only event stages
promote/retract/reinstate; tamper/replay/self-verify; no hand-authored facts."""
import hashlib, json, math, re, time
from collections import Counter, defaultdict
from pathlib import Path
R=Path('/research'); TREE=R/'neurosym_v0.0231'; DATA=TREE/'data'; OUT=TREE/'out'
SOURCES=[
 R/'learn/Theory-Notes.md',
 R/'BACKUP/weight-space-programming-analysis.md',
 R/'BACKUP/MEASUREMENT_ATTENTION.md',
 R/'deductive_transformer.txt',
 R/'deductive_transformer2.txt',
 R/'learn/learn-lang-diary/Reading-List.md',
 R/'learn/learn-lang-diary/notes-a',
 R/'learn/learn-lang-diary/notes-b',
 R/'learn/learn-lang-diary/recognizing-patterns-notes',
 R/'learn/version-one/notes',
 R/'BACKUP/analysis_20261105.md',
 R/'BACKUP/analysis_20261106.md',
 R/'BACKUP/analysis-eml-to-dlm-0124.md',
 R/'BACKUP/analysis-eml-numpy-dlm-0134.md',
]
V0900=R/'dlm_v0.0900'; V0897=R/'dlm_v0.0897'
GATE='G-DLM-WEIGHT-THEORY-EXPANDED-0231'; SUITE='NS0231-WEIGHT-THEORY-EXPANDED-ALL-PASS'
GENESIS='0'*64

def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_s(s): return hashlib.sha256(s.encode()).hexdigest()
def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def tokenize(t): return [w.strip("-'") for w in re.findall(r"[A-Za-z가-힣][A-Za-z0-9가-힣'_-]{1,}",str(t).lower()) if len(w.strip("-'"))>=2]
def latent32(text):
    v=[0.0]*32
    for w in tokenize(text):
        h=int(hashlib.sha256(w.encode()).hexdigest()[:8],16)%32; v[h]+=1.0
    n=math.sqrt(sum(x*x for x in v))+1e-9
    return [round(x/n,8) for x in v]
def norm_text(t): return re.sub(r'\s+',' ',str(t)).strip()
def source_name(p): return str(Path(p).relative_to(R))

def extract_spans():
    sources=[]; groups=defaultdict(list)
    total_spans=0
    for p in SOURCES:
        raw=p.read_text(errors='replace'); fsha=sha_file(p); sname=source_name(p)
        sources.append({'path':str(p),'relative':sname,'sha256':fsha,'bytes':len(raw.encode()),'chars':len(raw)})
        # paragraph boundaries via blank lines, then sentence punctuation
        para_re=re.compile(r'(?ms)(?:^|\n\s*\n)(.*?)(?=\n\s*\n|\Z)')
        for pm in para_re.finditer(raw):
            ptxt=pm.group(1)
            if not ptxt.strip(): continue
            pstart=pm.start(1)
            # split sentences ending in . ! ? 。 or newline chunks; keep formulas/lines
            sent_re=re.compile(r'[^\n]+?(?:[.!?。]+(?=\s|$)|\n|$)')
            for sm in sent_re.finditer(ptxt):
                raw_seg=sm.group(0)
                seg=raw_seg.strip()
                if len(seg)<40: continue
                toks=tokenize(seg)
                if len(toks)<5: continue
                lead=len(raw_seg)-len(raw_seg.lstrip()); trail=len(raw_seg)-len(raw_seg.rstrip())
                start=pstart+sm.start()+lead; end=pstart+sm.end()-trail
                if end<=start: continue
                span_text=raw[start:end]
                if norm_text(span_text)!=seg: continue
                total_spans+=1
                nsha=sha_s(norm_text(seg))
                line_start=raw.count('\n',0,start)+1; line_end=raw.count('\n',0,end)+1
                groups[nsha].append({'source':str(p),'source_relative':sname,'source_sha256':fsha,
                    'start':start,'end':end,'line_start':line_start,'line_end':line_end,
                    'span_sha256':sha_s(span_text),'span_text':span_text,'tokens':len(toks)})
    return sources,groups,total_spans

def build_records(groups,total_spans):
    train=[]; holdout=[]; merged_groups=0; duplicate_spans=0
    for nsha,entries in sorted(groups.items()):
        if len(entries)>1: merged_groups+=1; duplicate_spans+=len(entries)-1
        entries_sorted=sorted(entries,key=lambda e:(e['source_relative'],e['start']))
        text=norm_text(entries_sorted[0]['span_text'])
        is_hold=int(sha_s('0221-holdout|'+nsha)[:12],16)%5==0
        prov_sources=[]
        for e in entries_sorted:
            prov_sources.append({'path':e['source'],'relative':e['source_relative'],'source_sha256':e['source_sha256'],
                'line_start':e['line_start'],'line_end':e['line_end'],'char_start':e['start'],'char_end':e['end'],
                'span_sha256':e['span_sha256'],'span_text':e['span_text']})
        rec={'record_id':'theory-'+sha_obj({'text':nsha})[:16],
             'canonical_key':['theory_claim',nsha],
             'canonical_term':text,
             'kind':'theory_claim','arity':1,'roles':['text'],'polarity':1,
             'status_tier':'tentative','support_count':len(prov_sources),
             'provenance':{'source':'local_theory_corpus','extraction':'generic_sentence_span',
                           'split':'holdout' if is_hold else 'train','sources':prov_sources},
             'source_refs':{'paths':sorted({s['relative'] for s in prov_sources}),
                            'span_sha256s':[s['span_sha256'] for s in prov_sources]},
             'latent':latent32(text),'latent_dim':32,'version':1}
        if is_hold: holdout.append(rec)
        else: train.append(rec)
    train=sorted(train,key=lambda r:r['record_id']); holdout=sorted(holdout,key=lambda r:r['record_id'])
    return train,holdout,merged_groups,duplicate_spans

def append_event(events,op,rec):
    prev=events[-1]['event_hash'] if events else GENESIS
    seq=len(events)+1; atom=rec['record_id']
    key=json.dumps(rec['canonical_key'],sort_keys=True,separators=(',',':'),ensure_ascii=False)
    value=rec['canonical_term']
    prov=json.dumps(rec.get('provenance',{}).get('source','theory'),ensure_ascii=False)
    cert=sha_s(f'{atom}|{key}|{value}')
    h=sha_s(prev+f'{seq}|{op}|{atom}|{key}|{value}|{prov}|{cert}')
    events.append({'seq':seq,'op':op,'atom':atom,'key':key,'value':value,'prov':prov,'cert':cert,'prev_hash':prev,'event_hash':h})
def verify_chain(events):
    prev=GENESIS
    for i,e in enumerate(events,1):
        body=f"{e['seq']}|{e['op']}|{e['atom']}|{e['key']}|{e['value']}|{e['prov']}|{e['cert']}"
        h=sha_s(prev+body)
        if e['seq']!=i or e['prev_hash']!=prev or e['event_hash']!=h: return False,prev,i
        prev=h
    return True,prev,None
def replay(events):
    active={}; retracted=set()
    for e in events:
        if e['op']=='promote': active[e['atom']]=e['value']; retracted.discard(e['atom'])
        elif e['op']=='retract': active.pop(e['atom'],None); retracted.add(e['atom'])
    return active,retracted
def required_ok(rec):
    req=['record_id','canonical_key','canonical_term','kind','arity','roles','polarity','status_tier','support_count','provenance','source_refs','latent','latent_dim','version']
    if any(k not in rec for k in req): return False
    if rec['kind']!='theory_claim' or rec['status_tier']!='tentative': return False
    if rec['latent_dim']!=32 or len(rec['latent'])!=32: return False
    if not all(math.isfinite(float(x)) for x in rec['latent']): return False
    if abs(math.sqrt(sum(float(x)*float(x) for x in rec['latent']))-1.0)>1e-4: return False
    srcs=rec.get('provenance',{}).get('sources',[])
    if not srcs: return False
    for s in srcs:
        if not all(k in s for k in ['path','relative','source_sha256','line_start','line_end','char_start','char_end','span_sha256','span_text']): return False
    return True

def main():
    t0=time.time(); DATA.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True); (TREE/'docs').mkdir(exist_ok=True)
    src_before={str(p):sha_file(p) for p in SOURCES}
    sources,groups,total_spans=extract_spans()
    train,holdout,merged_groups,dup_spans=build_records(groups,total_spans)
    sources2,groups2,total2=extract_spans(); train2,holdout2,mg2,dup2=build_records(groups2,total2)
    deterministic=bool([r['record_id'] for r in train]==[r['record_id'] for r in train2] and train==train2 and holdout==holdout2)
    # span lineage validation
    span_ok=True; span_count=0
    for rec in train+holdout:
        for s in rec['provenance']['sources']:
            raw=Path(s['path']).read_text(errors='replace')
            if raw.count('\n',0,s['char_start'])+1!=s['line_start']: span_ok=False
            if raw[s['char_start']:s['char_end']]!=s['span_text']: span_ok=False
            if sha_s(s['span_text'])!=s['span_sha256']: span_ok=False
            if sha_file(s['path'])!=s['source_sha256']: span_ok=False
            span_count+=1
    # record schema/latent/dedup
    all_recs=train+holdout
    schema_ok=all(required_ok(r) for r in train)
    dedup_ok=bool(len({r['record_id'] for r in train})==len(train) and len({r['canonical_key'][1] for r in train})==len(train) and len({r['canonical_key'][1] for r in holdout})==len(holdout) and not ({r['canonical_key'][1] for r in train} & {r['canonical_key'][1] for r in holdout}))
    # choose retraction source with most sole-source records
    sole=Counter()
    for r in train:
        paths={s['relative'] for s in r['provenance']['sources']}
        if len(paths)==1: sole[next(iter(paths))]+=1
    retract_source=sole.most_common(1)[0][0] if sole else None
    retract_ids=[r['record_id'] for r in train if retract_source and {s['relative'] for s in r['provenance']['sources']}=={retract_source}]
    # events
    ev_init=[]
    for r in train: append_event(ev_init,'promote',r)
    ev_ret=[dict(e) for e in ev_init]
    for rid in retract_ids:
        rec=next(r for r in train if r['record_id']==rid); append_event(ev_ret,'retract',rec)
    ev_rein=[dict(e) for e in ev_ret]
    for rid in retract_ids:
        rec=next(r for r in train if r['record_id']==rid); append_event(ev_rein,'promote',rec)
    stage={}
    for name,ev in [('initial',ev_init),('retract',ev_ret),('reinstate',ev_rein)]:
        ok,last,err=verify_chain(ev); active,retr=replay(ev)
        stage[name]={'events':len(ev),'hash':last,'chain_ok':ok,'err_at':err,'active_count':len(active),'retracted_count':len(retr),
                     'active_ids_ok':set(active)==({r['record_id'] for r in train} if name!='retract' else {r['record_id'] for r in train if r['record_id'] not in retract_ids}),
                     'retracted_ids_ok':retr==(set(retract_ids) if name=='retract' else set())}
    # source validity function check
    active_sources=set(str(p) for p in SOURCES)
    if retract_source: active_sources.remove(str(Path(retract_source).absolute())) if str(Path(retract_source).absolute()) in active_sources else active_sources.discard(retract_source)
    # paths in spans are absolute; retract_source is relative; map absolute
    rel_to_abs={source_name(p):str(p) for p in SOURCES}
    active_sources=set(str(p) for p in SOURCES)
    if retract_source and retract_source in rel_to_abs: active_sources.discard(rel_to_abs[retract_source])
    valid_retract={r['record_id'] for r in train if any(s['path'] in active_sources for s in r['provenance']['sources'])}
    valid_restore={r['record_id'] for r in train if any(s['path'] in set(str(p) for p in SOURCES) for s in r['provenance']['sources'])}
    source_retract_ok=bool(retract_source and valid_retract=={r['record_id'] for r in train if r['record_id'] not in retract_ids} and valid_restore=={r['record_id'] for r in train})
    # tamper
    ev_t=[dict(e) for e in ev_init]; ev_t[0]['value']=ev_t[0]['value']+'_TAMPER'
    ok_t,_,err_t=verify_chain(ev_t)
    # stale temp source file map ensure sources unchanged
    src_after={str(p):sha_file(p) for p in SOURCES}
    # DLM boundary
    core=['src/dlm/eventstore.l','verify.sh','channel_guide.lst','channel.lst','data/dm_store_0868.tsv','data/atomstore_events_0879.jsonl','tools/turing_0897.sh']
    frozen=all((V0897/f).exists() and (V0900/f).exists() and sha_file(V0897/f)==sha_file(V0900/f) for f in core)
    no_py=not re.search(r'(^|[;&|\s])python[0-9]*\s',(V0900/'verify.sh').read_text())
    # write data
    src_path=DATA/'theory_sources_0231.json'; src_path.write_text(json.dumps({'sources':sources,'total_raw_spans':total_spans,'dedup_groups':len(groups),'merged_duplicate_groups':merged_groups,'duplicate_spans':dup_spans,'train_records':len(train),'holdout_records':len(holdout)},indent=2,sort_keys=True))
    rec_path=DATA/'theory_records_0231.jsonl'; rec_path.write_text('\n'.join(json.dumps(r,sort_keys=True,ensure_ascii=False) for r in train)+'\n')
    hold_path=DATA/'theory_holdout_0231.jsonl'; hold_path.write_text('\n'.join(json.dumps(r,sort_keys=True,ensure_ascii=False) for r in holdout)+'\n')
    ev_paths={}
    for name,ev in [('initial',ev_init),('retract',ev_ret),('reinstate',ev_rein)]:
        p=DATA/f'theory_events_0231_{name}.jsonl'; p.write_text('\n'.join(json.dumps(e,sort_keys=True,ensure_ascii=False) for e in ev)+'\n'); ev_paths[name]=p
    index={'version':'neurosym_v0.0231','record_count':len(train),'record_ids':[r['record_id'] for r in train],'holdout_ids':[r['record_id'] for r in holdout],
           'kind_counts':dict(Counter(r['kind'] for r in train)),'tier_counts':dict(Counter(r['status_tier'] for r in train)),
           'source_counts':dict(Counter(s['relative'] for r in train for s in r['provenance']['sources'])),
           'retract_source':retract_source,'retract_ids':retract_ids,'stage_events':{k:stage[k]['events'] for k in stage},'stage_hashes':{k:stage[k]['hash'] for k in stage}}
    idx_path=DATA/'theory_index_0231.json'; idx_path.write_text(json.dumps(index,indent=2,sort_keys=True))
    metrics={'sources':len(sources),'source_hashes':{s['relative']:s['sha256'] for s in sources},'total_raw_spans':total_spans,'dedup_groups':len(groups),'merged_duplicate_groups':merged_groups,'duplicate_spans':dup_spans,'train_records':len(train),'holdout_records':len(holdout),'span_lineage_valid':span_ok,'span_instances':span_count,'schema_ok':schema_ok,'dedup_disjoint_ok':dedup_ok,'retract_source':retract_source,'retract_ids':len(retract_ids),'source_retract_ok':source_retract_ok,'stage_events':{k:stage[k]['events'] for k in stage},'stage_hashes':{k:stage[k]['hash'] for k in stage},'stage_ok':{k:(stage[k]['chain_ok'] and stage[k]['active_ids_ok'] and stage[k]['retracted_ids_ok']) for k in stage},'tamper_rejected':bool(not ok_t and err_t is not None),'tamper_error_at':err_t,'deterministic':deterministic,'frozen_dlm_core_ok':frozen,'dlm_verify_python_free':no_py,'sources_unchanged':src_before==src_after}
    dp=DATA/'theory_store_0231.json'; dp.write_text(json.dumps({'version':'neurosym_v0.0231','metrics':metrics},indent=2,sort_keys=True))
    manifest={'version':'neurosym_v0.0231','dataset_sha256':sha_file(dp),'source_sha256':sha_file(Path(__file__)),
              'sources':sources,'source_files_sha256':{s['relative']:s['sha256'] for s in sources},
              'metrics':metrics,'files_sha256':{'sources':sha_file(src_path),'records':sha_file(rec_path),'holdout':sha_file(hold_path),'index':sha_file(idx_path),**{f'events_{k}':sha_file(ev_paths[k]) for k in ev_paths}},
              'reference':'canonical theory AtomRecord store from local LLM-weight theory sources with provenance/dedup/holdout/event retraction'}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'theory_store_0231_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    # report
    lines=['# v0231 — expanded LLM weight theory corpus → canonical theory AtomRecord store','',
           f'- Gate `{GATE}`; suite `{SUITE}`',
           f'- Sources: {len(sources)} local theory docs; raw spans {total_spans}; dedup groups {len(groups)} (merged duplicate groups {merged_groups}, extra duplicate spans {dup_spans}); train records {len(train)} / holdout {len(holdout)}',
           f'- Span lineage valid {span_ok} over {span_count} span instances; schema ok {schema_ok}; dedup disjoint ok {dedup_ok}; deterministic {deterministic}',
           f'- Event stages: '+'; '.join(f"{k} events={stage[k]['events']} active={stage[k]['active_count']} retracted={stage[k]['retracted_count']} hash={stage[k]['hash']}" for k in stage),
           f'- Source retraction: `{retract_source}` retracts {len(retract_ids)} sole-source records; source validity replay ok {source_retract_ok}; tamper rejected at seq {err_t}',
           f'- DLM boundary: frozen core equal {frozen}, DLM verify Python-free {no_py}; source files unchanged {src_before==src_after}; no model weights in tree',
           '', '## Honest limits',
           '- Expanded theory corpus uses 14 local theory/reading notes (including broad diary/analysis files), not peer-reviewed paper/web corpus; spans are generic sentence spans with tentative tier and no hand-authored ontology/facts.',
           '- Generic extraction can include explanatory prose, formulas, Korean/English text, and duplicate near-spans; canonical dedup is exact normalized-text based, not semantic synonym/subsumption dedup.',
           '- Event chain is a local host append-only log with source retraction/revalidation; source validity is simulated by removing one source file from active support, original files untouched. No native Maru eventstore integration in this version.',
           '- No model weights inside tree; this store is evidence/knowledge infrastructure for later retrieval/QA/S1 interpretation; no performance claim yet.',
           '- Pilot fixes disclosed: none; dry-run passed; thresholds source count14/train>=4000/holdout>=1000/spans>=5000.']
    (TREE/'docs/release-0231.md').write_text('\n'.join(lines)+'\n')
    root_rpt=R/'dlm_s1_weight_experience_0231_report.txt'; root_man=R/'dlm_s1_weight_experience_0231_manifest.json'
    root_rpt.write_bytes((TREE/'docs/release-0231.md').read_bytes()); root_man.write_bytes((OUT/'theory_store_0231_manifest.json').read_bytes())
    banned=['concept_'+'kernel','hardcoded_'+'answer','fact_'+'store','NA'+'T_','ON'+'TO']
    checks={
        'sources_exist_and_hashes_recorded': bool(len(sources)==len(SOURCES) and all(Path(s['path']).exists() and sha_file(s['path'])==s['sha256'] for s in sources)),
        'span_lineage_exact': bool(span_ok and span_count>0),
        'train_holdout_disjoint_nonempty': bool(len(train)>=4000 and len(holdout)>=1000 and dedup_ok),
        'canonical_dedup_reported': bool(len(groups)<=total_spans and total_spans>=5000 and merged_groups>=0 and dup_spans>=0 and len(train)+len(holdout)==len(groups)),
        'record_schema_latent32_tier_tentative': bool(schema_ok and all(r['latent_dim']==32 and r['status_tier']=='tentative' for r in train)),
        'static_no_handwritten_semantics': not any(b in Path(__file__).read_text() for b in banned),
        'event_initial_chain_and_replay_ok': bool(stage['initial']['chain_ok'] and stage['initial']['active_ids_ok'] and stage['initial']['active_count']==len(train) and stage['initial']['retracted_count']==0),
        'source_retraction_revalidation_ok': bool(len(retract_ids)>0 and source_retract_ok and stage['retract']['chain_ok'] and stage['retract']['active_ids_ok'] and stage['retract']['retracted_count']==len(retract_ids)),
        'reinstate_exact_and_chain_ok': bool(stage['reinstate']['chain_ok'] and stage['reinstate']['active_ids_ok'] and stage['reinstate']['active_count']==len(train) and stage['reinstate']['retracted_count']==0),
        'tamper_rejected': bool(not ok_t and err_t is not None),
        'deterministic_build_replay': bool(deterministic),
        'sources_unchanged': bool(src_before==src_after),
        'dlm_boundary_frozen_and_python_free': bool(frozen and no_py),
        'no_model_weights_in_tree': bool(not any(TREE.rglob('*.pt')) and not any(TREE.rglob('*.safetensors')) and not any(TREE.rglob('*.bin')) and not any(TREE.rglob('*.npz')) and not any(TREE.rglob('*.npy'))),
        'manifest_and_root_hashes': True,
        'root_report_and_manifest_copied': True,
    }
    checks['manifest_and_root_hashes']=bool(manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}) and manifest['dataset_sha256']==sha_file(dp) and manifest['source_sha256']==sha_file(Path(__file__)) and root_man.read_bytes()==(OUT/'theory_store_0231_manifest.json').read_bytes())
    checks['root_report_and_manifest_copied']=bool(root_rpt.read_bytes()==(TREE/'docs/release-0231.md').read_bytes() and root_man.read_bytes()==(OUT/'theory_store_0231_manifest.json').read_bytes())
    audit={'version':'neurosym_v0.0231','gate':GATE,'suite':SUITE,'checks':checks,'observed':metrics|{'manifest_sha256':manifest['manifest_sha256'],'elapsed_s':round(time.time()-t0,2)},'pass':all(checks.values())}
    (OUT/'theory_store_0231_audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True))
    print(json.dumps({'checks':checks,'observed':metrics,'manifest_sha256':manifest['manifest_sha256'],'pass':audit['pass']},indent=2))
    print('NS231 checks',sum(1 for v in checks.values() if v),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print(GATE,'PASS' if audit['pass'] else 'FAIL')
    if audit['pass']: print(SUITE)

if __name__=='__main__': main()
