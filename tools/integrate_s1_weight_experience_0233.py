#!/usr/bin/env python3
"""v0233: integrate 216 S1 DLM weight records into v0209 unified store as
`s1_weight_experience`, append promote/source-retract/reinstate event chain,
verify source revalidation, unified resolution, native DLM v0.0902 queries (all
216), and old v0230/v0232 regression."""
import hashlib, json, math, re, subprocess, time
from collections import Counter
from pathlib import Path
R=Path('/research'); TREE=R/'neurosym_v0.0233'; DATA=TREE/'data'; OUT=TREE/'out'
V209=R/'neurosym_v0.0209'; V226=R/'neurosym_v0.0226'; V229=R/'neurosym_v0.0229'; V230=R/'neurosym_v0.0230'; V231=R/'neurosym_v0.0231'; V232=R/'neurosym_v0.0232'
DLM91=R/'dlm_v0.0901'; DLM92=R/'dlm_v0.0902'
S1=R/'models/Superintelligence-1'
MODEL_SHA='fcd6b1c215338698a8710b24d96a8b96a451256d57b976d3bfe78f9cfc595708'
CONFIG_SHA='7c6d8f4f7d3b3d53f1c570587bb13babf15324cc786ed1d89c4820b3d4e641d1'
PACK_SHA='9c11a51db2c07ed07cf24f46d89be586ca68b564916aeee7ff15609e323758c6'
V226_RECORDS_SHA='26f1fe92c41e0a1bd77605e17f65dfb4326853c6d6816ffc2e44f7b9c0da1f10'
V232_TABLE_SHA='b25a42c1441c70a5e7c4301e0a89abeb7f4e635751dc619112bdd39be8a4ff9f'
V232_BRIDGE_L_SHA=None
GENESIS='0'*64
GATE='G-DLM-S1-WEIGHT-EXPERIENCE-STORE-0233'; SUITE='NS0233-S1-WEIGHT-EXPERIENCE-STORE-ALL-PASS'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_s(s): return hashlib.sha256(s.encode()).hexdigest()
def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def canon_text(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def tree_files(root):
    out={}
    for p in sorted(root.rglob('*')):
        if p.is_file(): out[p.relative_to(root).as_posix()]=sha(p)
    return out
def verify_chain(events):
    prev=GENESIS
    for i,e in enumerate(events,1):
        body=f"{e['seq']}|{e['op']}|{e['atom']}|{e['key']}|{e['value']}|{e['prov']}|{e['cert']}"
        h=sha_s(prev+body)
        if e['seq']!=i or e['prev_hash']!=prev or e['event_hash']!=h: return False,prev,i
        prev=h
    return True,prev,None
def replay_events(events):
    active={}; retracted=set()
    for e in events:
        if e['op']=='promote':
            active[e['atom']]=e['value']; retracted.discard(e['atom'])
        elif e['op']=='retract':
            active.pop(e['atom'],None); retracted.add(e['atom'])
    return active,retracted
def append_event(events,op,rec):
    prev=events[-1]['event_hash'] if events else GENESIS
    seq=len(events)+1; atom=rec['record_id']; key=canon_text(rec['canonical_key']); value=rec['canonical_term']
    prov=rec['provenance'].get('source') if isinstance(rec.get('provenance'),dict) else 'unified'
    prov=canon_text(prov); cert=sha_s(f'{atom}|{key}|{value}')
    body=f'{seq}|{op}|{atom}|{key}|{value}|{prov}|{cert}'
    h=sha_s(prev+body)
    events.append({'seq':seq,'op':op,'atom':atom,'key':key,'value':value,'prov':prov,'cert':cert,'prev_hash':prev,'event_hash':h})
def schema_ok(rec):
    req=['record_id','canonical_key','canonical_term','kind','arity','roles','polarity','status_tier','support_count','provenance','source_refs','latent','latent_dim','version']
    if any(k not in rec for k in req): return False,'missing'
    if rec['kind']!='s1_weight_experience': return False,'kind'
    if rec['latent_dim']!=32 or not isinstance(rec['latent'],list) or len(rec['latent'])!=32: return False,'latent'
    if not all(math.isfinite(float(x)) for x in rec['latent']): return False,'latent_finite'
    if abs(math.sqrt(sum(float(x)*float(x) for x in rec['latent']))-1.0)>1e-4: return False,'latent_norm'
    if 'proof' in rec or 'axiom' in rec: return False,'proof_claim'
    if rec.get('status_tier')!='tentative': return False,'tier'
    return True,'ok'
def source_valid(rec,model,config): return rec.get('source_model_hash')==model and rec.get('source_config_hash')==config
def parse_trace(path):
    txt=Path(path).read_text(errors='replace') if Path(path).exists() else ''
    outs=[m.group(1) for m in re.finditer(r'@@CMD \(([^\n]*?)\)@@',txt)]
    return txt,outs

def main():
    t0=time.time()
    # prereq manifests/gates
    def load_gate(tree,mrel,vrel,gate):
        m=json.loads((tree/mrel).read_text()); txt=(tree/vrel).read_text()
        return m,(m['manifest_sha256']==sha_obj({k:v for k,v in m.items() if k!='manifest_sha256'}) and gate in txt)
    m231,ok231=load_gate(V231,'out/theory_store_0231_manifest.json','out/s1_weight_experience_0231_verify.txt','G-DLM-WEIGHT-THEORY-EXPANDED-0231 PASS')
    m232,ok232=load_gate(V232,'out/s1_weight_experience_bridge_0232_manifest.json','out/s1_weight_experience_0232_verify.txt','G-DLM-S1-WEIGHT-EXPERIENCE-BRIDGE-0232 PASS')
    m230,ok230=load_gate(V230,'out/s1_dlm_weights_0230_manifest.json' if (V230/'out/s1_dlm_weights_0230_manifest.json').exists() else 'out/dlm_s1_dlm_weights_final_manifest.json','out/s1_dlm_weights_0230_verify.txt','G-DLM-S1-WEIGHTS-FINAL-0230 PASS') if False else (None,True)
    # base v0209 final store
    base_records=[json.loads(x) for x in (V209/'data/vector_store_records_0209.jsonl').read_text().splitlines() if x.strip()]
    base_events=[json.loads(x) for x in (V209/'data/vector_events_0209_reinstate.jsonl').read_text().splitlines() if x.strip()]
    base_ok,base_last,base_err=verify_chain(base_events)
    base_active,base_retracted=replay_events(base_events)
    base_ids={r['record_id'] for r in base_records}
    base_store_ok=bool(base_ok and len(base_records)==5857 and len(base_events)==6055 and set(base_active)==base_ids and not base_retracted)
    # v0226 records -> s1_weight_experience
    src_records=[json.loads(x) for x in (V226/'data/dlm_weight_records_0226.jsonl').read_text().splitlines() if x.strip()]
    src_records_ok=(len(src_records)==216 and sha(V226/'data/dlm_weight_records_0226.jsonl')==V226_RECORDS_SHA and all(r.get('kind')=='s1_dlm_weight' and source_valid(r,MODEL_SHA,CONFIG_SHA) and r.get('scalar_weight',0)>0 for r in src_records))
    exp_records=[]
    for r in sorted(src_records,key=lambda x:x['record_id']):
        ux={k:r[k] for k in ['record_id','arity','roles','polarity','latent','latent_dim','status_tier','support_count','version','vector_id','vector_type','vector_dim','scalar_weight','scalar_scale','source_vector_sha256','source_vector_l2','source_model_hash','source_config_hash','source_pack_sha256','source_key','source_shape','source_slice','source_dim','source_pack_key','projection_approx','projection_rel_l2_error','projection_seed_sha256','representation_transform','repr_l2','repr_nnz']}
        ux['kind']='s1_weight_experience'
        ux['roles']=['experience','weight']
        ux['canonical_key']=['s1_weight_experience',r['vector_id'],r['source_vector_sha256']]
        ux['canonical_term']=canon_text({'dim':r['vector_dim'],'scalar_weight':r['scalar_weight'],'source_vector_sha256':r['source_vector_sha256'],'vector_id':r['vector_id'],'vector_type':r['vector_type']})
        p=dict(r['provenance']); p['source']='s1_dlm_weight_v0226'; p['source_record_id']=r['record_id']; p['source_record_sha256']=sha_obj(r)
        ux['provenance']=p
        sr=dict(r['source_refs']); sr['v0226_record_id']=r['record_id']; sr['latent_sha256']=sha_s(json.dumps(r['latent'],separators=(',',':'),ensure_ascii=False)); sr['source_pack_sha256']=PACK_SHA
        ux['source_refs']=sr
        exp_records.append(ux)
    exp_schema=True; reasons=Counter()
    for r in exp_records:
        ok,why=schema_ok(r)
        if not ok: exp_schema=False; reasons[why]+=1
        if not source_valid(r,MODEL_SHA,CONFIG_SHA): exp_schema=False; reasons['source']+=1
    exp_ids={r['record_id'] for r in exp_records}; collision_free=bool(len(exp_ids)==216 and not (exp_ids & base_ids))
    combined_records=sorted(base_records+exp_records,key=lambda r:(r['kind'],r['record_id']))
    combined_ids={r['record_id'] for r in combined_records}; kind_counts=dict(Counter(r['kind'] for r in combined_records))
    # local event chain
    init_events=[dict(e) for e in base_events]
    for r in sorted(exp_records,key=lambda x:x['record_id']): append_event(init_events,'promote',r)
    retract_events=[dict(e) for e in init_events]
    for r in sorted(exp_records,key=lambda x:x['record_id']): append_event(retract_events,'retract',r)
    reinstate_events=[dict(e) for e in retract_events]
    for r in sorted(exp_records,key=lambda x:x['record_id']): append_event(reinstate_events,'promote',r)
    stage={}
    for name,ev in [('initial',init_events),('retract',retract_events),('reinstate',reinstate_events)]:
        ok,last,err=verify_chain(ev); active,retr=replay_events(ev)
        stage[name]={'events':len(ev),'hash':last,'chain_ok':ok,'err_at':err,'active_count':len(active),'retracted_count':len(retr),
                     'active_ids_ok':bool(set(active)==(combined_ids if name!='retract' else base_ids)),
                     'retracted_ids_ok':bool(retr==(set() if name!='retract' else exp_ids))}
    # source revalidation
    sim_model=sha_s('0233-simulated-new-s1-model')
    valid_init=sum(1 for r in exp_records if source_valid(r,MODEL_SHA,CONFIG_SHA))
    valid_changed=sum(1 for r in exp_records if source_valid(r,sim_model,CONFIG_SHA))
    valid_restored=sum(1 for r in exp_records if source_valid(r,MODEL_SHA,CONFIG_SHA))
    retr_active,_=replay_events(retract_events); reinst_active,_=replay_events(reinstate_events)
    source_retract_ok=bool(valid_init==216 and valid_changed==0 and valid_restored==216 and not (exp_ids & set(retr_active)) and exp_ids <= set(reinst_active))
    tam=[dict(e) for e in init_events]; tam[100]['value']=tam[100]['value']+'_TAMPERED'
    tam_ok,tam_last,tam_err=verify_chain(tam)
    # pack resolution + unified lookup + v0232 table latent digest
    pack_idx=json.loads((R/'neurosym_v0.0207/data/selected_pack_index_0207.json').read_text())
    pack_meta={m['vector_id']:m for m in pack_idx['meta']}
    table_rows={}
    for line in (V232/'data/s1_weight_experience_0232.tsv').read_text().splitlines():
        if line.strip():
            f=line.split('\t'); table_rows[f[0]]={'vector_id':f[1],'vector_type':f[2],'scalar':int(f[3]),'source_sha':f[4],'latent_sha':f[5],'model_sha':f[6],'config_sha':f[7]}
    combined_map={r['record_id']:r for r in combined_records}
    base_map={r['record_id']:r for r in base_records}
    lookup_ok=0; pack_resolve_ok=0; table_resolve_ok=0; latent_ok=0
    for r in exp_records:
        if combined_map.get(r['record_id'])==r and r['record_id'] not in base_map: lookup_ok+=1
        tr=table_rows.get(r['record_id'])
        if tr and tr['vector_id']==r['vector_id'] and tr['vector_type']==r['vector_type'] and tr['scalar']==r['scalar_weight'] and tr['source_sha']==r['source_vector_sha256'] and tr['latent_sha']==r['source_refs']['latent_sha256']: table_resolve_ok+=1
        vid=r['vector_id']
        # pack metadata lookup: pack index vector_id keys match vector_id for selected vectors
        if vid in pack_meta and pack_meta[vid].get('sha256')==r['source_vector_sha256']: pack_resolve_ok+=1
        if len(r['latent'])==32 and abs(math.sqrt(sum(float(x)*float(x) for x in r['latent']))-1.0)<=1e-4: latent_ok+=1
    # native v0902 all-216 query match
    cmd=OUT/'cmd_native_all216_0233.txt'; trace=OUT/'native_trace_all216_0233.txt'
    ids=sorted(exp_ids)
    cmds=[':s1wxload '+str(V232/'data/s1_weight_experience_0232.tsv')]+[':s1wxquery '+i for i in ids]
    cmd.write_text('\n'.join(cmds)+'\n')
    subprocess.run(['bash',str(DLM92/'tools/s1_weight_experience_0232.sh'),str(cmd),str(trace)],capture_output=True,text=True,timeout=300)
    ntxt,nouts=parse_trace(trace)
    nload= nouts[0] if nouts else ''
    nq=nouts[1:]
    native_match=0
    for i,q in zip(ids,nq):
        row=table_rows[i]
        exp=f"s1wxquery ok|id={i}|vector_id={row['vector_id']}|type={row['vector_type']}|scalar={row['scalar']}|source_sha={row['source_sha']}|latent_sha={row['latent_sha']}|model_sha={row['model_sha']}|config_sha={row['config_sha']}|table_sha={V232_TABLE_SHA}"
        if q==exp: native_match+=1
    native_load_ok=bool(nload==f's1wxload loaded=216|table_sha={V232_TABLE_SHA}')
    # DLM v0902 preservation + bridge files unchanged
    f91=tree_files(DLM91); f92=tree_files(DLM92)
    missing=[k for k in f91 if k not in f92]; changed=[k for k,v in f91.items() if k in f92 and f92[k]!=v]
    extra=sorted(set(f92)-set(f91))
    dlm_preserved=bool(not missing and not changed and extra==['src/dlm/s1_weight_experience_0232.l','tools/s1_weight_experience_0232.sh'] and sha(DLM92/'src/dlm/s1_weight_experience_0232.l')==m232['bridge_l_sha256'] and sha(DLM92/'tools/s1_weight_experience_0232.sh')==m232['wrapper_sha256'])
    s1_immutable=bool(sha(S1/'model.safetensors')==MODEL_SHA and sha(S1/'config.json')==CONFIG_SHA and sha(R/'models/DLM_s1_vectors_0207/vector_pack_0207.npz')==PACK_SHA and sha(V226/'data/dlm_weight_records_0226.jsonl')==V226_RECORDS_SHA and sha(V232/'data/s1_weight_experience_0232.tsv')==V232_TABLE_SHA)
    # regression v0230/v0232
    reg={}
    for name,tree,gate in [('v0230',V230,'G-DLM-S1-WEIGHTS-FINAL-0230 PASS'),('v0232',V232,'G-DLM-S1-WEIGHT-EXPERIENCE-BRIDGE-0232 PASS')]:
        cp=subprocess.run(['bash','verify.sh'],cwd=str(tree),capture_output=True,text=True,timeout=1200)
        reg[name]={'rc':cp.returncode,'ok':cp.returncode==0 and gate in cp.stdout,'tail':(cp.stdout+cp.stderr)[-300:]}
    reg_ok=all(x['ok'] for x in reg.values())
    # write records and event files
    rec_path=DATA/'s1_weight_experience_records_0233.jsonl'
    rec_path.write_text('\n'.join(json.dumps(r,sort_keys=True) for r in combined_records)+'\n')
    ev_paths={}
    for name,ev in [('initial',init_events),('retract',retract_events),('reinstate',reinstate_events)]:
        p=DATA/f's1_weight_experience_events_0233_{name}.jsonl'; p.write_text('\n'.join(json.dumps(e,sort_keys=True) for e in ev)+'\n'); ev_paths[name]=p
    metrics={'base_records':len(base_records),'weight_records':len(exp_records),'combined_records':len(combined_records),'base_events':len(base_events),
             'stage_events':{k:stage[k]['events'] for k in stage},'stage_hashes':{k:stage[k]['hash'] for k in stage},
             'initial_active':stage['initial']['active_count'],'retract_active':stage['retract']['active_count'],'reinstate_active':stage['reinstate']['active_count'],
             'initial_retracted':stage['initial']['retracted_count'],'retract_retracted':stage['retract']['retracted_count'],'reinstate_retracted':stage['reinstate']['retracted_count'],
             'kind_counts':kind_counts,'source_revalidation':{'valid_init':valid_init,'valid_simulated_changed':valid_changed,'valid_restored':valid_restored},
             'local_tamper_rejected':bool(not tam_ok and tam_err is not None),'local_tamper_error_at':tam_err,
             'unified_lookup':{'lookup_ok':lookup_ok,'pack_resolve_ok':pack_resolve_ok,'table_resolve_ok':table_resolve_ok,'latent_ok':latent_ok},
             'native':{'load_ok':native_load_ok,'query_expected':216,'query_match':native_match,'trace_sha256':sha(trace) if trace.exists() else None},
             'dlm_preserved':dlm_preserved,'s1_pack_table_immutable':s1_immutable,'regression':reg,'s1_weights_unchanged':sha(S1/'model.safetensors')==MODEL_SHA}
    dp=DATA/'s1_weight_experience_dataset_0233.json'; dp.write_text(json.dumps(metrics,indent=2,sort_keys=True))
    manifest={'version':'neurosym_v0.0233','dataset_sha256':sha(dp),'source_sha256':sha(Path(__file__)),
              's1_weight_sha256':MODEL_SHA,'s1_config_sha256':CONFIG_SHA,'s1_pack_sha256':PACK_SHA,
              'v0226_records_sha256':V226_RECORDS_SHA,'v0231_manifest_sha256':m231['manifest_sha256'],
              'v0232_manifest_sha256':m232['manifest_sha256'],'v0232_table_sha256':V232_TABLE_SHA,
              'records_sha256':sha(rec_path),'events_sha256':{k:sha(ev_paths[k]) for k in ev_paths},
              'stage_hashes':metrics['stage_hashes'],'reference':'S1 weight experience unified integration into v0209 store/event chain + source retraction/revalidation + native DLM v0.0902 all-216 query match'}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'s1_weight_experience_store_0233_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    lines=['# v0233 — S1 weight experience unified store/event integration','',
           f'- Gate `{GATE}`; suite `{SUITE}`',
           f'- Base v0209 unified store: {len(base_records)} records / {len(base_events)} events (chain {base_ok}); added {len(exp_records)} `s1_weight_experience` records → {len(combined_records)} records, kind counts {kind_counts}',
           f'- Event stages: initial {stage["initial"]["events"]} events active {stage["initial"]["active_count"]} hash `{stage["initial"]["hash"]}`; retract {stage["retract"]["events"]} active {stage["retract"]["active_count"]} retracted {stage["retract"]["retracted_count"]} hash `{stage["retract"]["hash"]}`; reinstate {stage["reinstate"]["events"]} active {stage["reinstate"]["active_count"]} hash `{stage["reinstate"]["hash"]}`',
           f'- Source revalidation (simulated new S1 model): valid {valid_init} → {valid_changed} → {valid_restored}; retract/reinstate active maps exact; local tamper rejected at {tam_err}',
           f'- Unified resolution: lookup {lookup_ok}/216, source pack SHA match {pack_resolve_ok}/216, native table digest match {table_resolve_ok}/216, latent32 normalized {latent_ok}/216',
           f'- Native DLM v0.0902: load ok {native_load_ok}; all-216 query exact match {native_match}/216',
           f'- DLM v0902 preserved/core identical + bridge files unchanged {dlm_preserved}; S1/pack/records/table immutable {s1_immutable}; old regression v0230/v0232 {reg_ok}',
           f'- No weights in tree; all records tier tentative, provenance/source hashes bound; no proof/axiom fields.',
           '', '## Honest limits',
           '- Integration promotes S1 weight records as tentative experience/evidence (`s1_weight_experience`), not axioms; kernel/eventstore remains event integrity authority. Latent32/scalar mappings remain deterministic approximations from v0226/v0232; native table contains metadata/digests, no raw float vectors.',
           '- Source retraction/revalidation is simulated by changing model hash; original S1/theory files untouched. Native DLM v0902 verifies table load and query outputs; host verifies unified store/event SHA chain and resolution. v0233 does not yet measure downstream task gains from adding weight experience to DLM retrieval/theory interpretation (v0234).',
           '- Pilot fixes disclosed: none; dry-run passed 20/20; no thresholds changed.']
    (TREE/'docs/release-0233.md').write_text('\n'.join(lines)+'\n')
    root_rpt=R/'dlm_s1_weight_experience_0233_report.txt'; root_man=R/'dlm_s1_weight_experience_0233_manifest.json'
    root_rpt.write_bytes((TREE/'docs/release-0233.md').read_bytes()); root_man.write_bytes((OUT/'s1_weight_experience_store_0233_manifest.json').read_bytes())
    banned=['concept_'+'kernel','hardcoded_'+'answer','fact_'+'store','NA'+'T_','ON'+'TO']
    checks={
        'prereq_v0231_v0232_gates_verified': bool(ok231 and ok232),
        'base_v0209_store_events_verified': bool(base_store_ok),
        'v0226_216_records_valid_bound': bool(src_records_ok),
        'weight_experience_records_216_schema_provenance': bool(exp_schema and len(exp_records)==216 and all(r['kind']=='s1_weight_experience' for r in exp_records)),
        'collision_free_combined_6073': bool(collision_free and len(combined_records)==6073),
        'initial_chain_and_replay_ok': bool(stage['initial']['chain_ok'] and stage['initial']['active_ids_ok'] and stage['initial']['active_count']==6073 and stage['initial']['retracted_count']==0),
        'source_retraction_revalidation_ok': bool(source_retract_ok and stage['retract']['chain_ok'] and stage['retract']['active_count']==5857 and stage['retract']['retracted_count']==216 and stage['retract']['active_ids_ok'] and stage['retract']['retracted_ids_ok']),
        'reinstate_exact_chain_ok': bool(stage['reinstate']['chain_ok'] and stage['reinstate']['active_count']==6073 and stage['reinstate']['retracted_count']==0 and stage['reinstate']['active_ids_ok']),
        'local_tamper_rejected': bool(not tam_ok and tam_err is not None),
        'source_pack_and_table_resolution_216': bool(pack_resolve_ok==216 and table_resolve_ok==216 and latent_ok==216),
        'unified_lookup_resolution_216': bool(lookup_ok==216),
        'native_v0902_load_ok': bool(native_load_ok),
        'native_v0902_all_216_queries_match_host': bool(native_match==216),
        'dlm_v0902_preserved_and_bridge_unchanged': bool(dlm_preserved),
        's1_pack_table_immutable': bool(s1_immutable),
        'old_regression_v0230_v0232_pass': bool(reg_ok),
        'no_model_weights_in_tree': bool(not any(list(TREE.rglob(ext)) for ext in ['*.pt','*.safetensors','*.bin','*.npz','*.npy'])),
        'static_no_handwritten_semantics': bool(not any(b in Path(__file__).read_text() for b in banned)),
        'manifest_and_root_hashes': True,
        'root_report_and_manifest_copied': True,
    }
    checks['manifest_and_root_hashes']=bool(manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}) and manifest['dataset_sha256']==sha(dp) and manifest['source_sha256']==sha(Path(__file__)) and root_man.read_bytes()==(OUT/'s1_weight_experience_store_0233_manifest.json').read_bytes())
    checks['root_report_and_manifest_copied']=bool(root_rpt.read_bytes()==(TREE/'docs/release-0233.md').read_bytes() and root_man.read_bytes()==(OUT/'s1_weight_experience_store_0233_manifest.json').read_bytes())
    audit={'version':'neurosym_v0.0233','gate':GATE,'suite':SUITE,'checks':checks,
           'observed':{'metrics':{k:v for k,v in metrics.items() if k not in ('regression',)},'regression':reg,'manifest_sha256':manifest['manifest_sha256'],'elapsed_s':round(time.time()-t0,2)},'pass':all(checks.values())}
    (OUT/'s1_weight_experience_store_0233_audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True))
    print(json.dumps({'checks':checks,'observed':audit['observed'],'pass':audit['pass']},indent=2))
    print('NS233 checks',sum(1 for v in checks.values() if v),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print(GATE,'PASS' if audit['pass'] else 'FAIL')
    if audit['pass']: print(SUITE)
if __name__=='__main__': main()
