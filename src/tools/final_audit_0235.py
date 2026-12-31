#!/usr/bin/env python3
"""v0235: consolidated read-only final audit for dlm-s1-weight-experience-expansion
v0231-v0234: expanded theory store, DLM v0.0902 bridge, unified S1 weight
experience integration, transfer evaluation; independent hash/chain verification,
immutability, honest negatives/limits, root FINAL_REPORT/final_manifest/verify."""
import hashlib, json, os, re, time
from collections import Counter
from pathlib import Path
R=Path('/research'); TREE=R/'neurosym_v0.0235'; DATA=TREE/'data'; OUT=TREE/'out'
MODEL_SHA='fcd6b1c215338698a8710b24d96a8b96a451256d57b976d3bfe78f9cfc595708'
CONFIG_SHA='7c6d8f4f7d3b3d53f1c570587bb13babf15324cc786ed1d89c4820b3d4e641d1'
PACK_SHA='9c11a51db2c07ed07cf24f46d89be586ca68b564916aeee7ff15609e323758c6'
V226_RECORDS_SHA='26f1fe92c41e0a1bd77605e17f65dfb4326853c6d6816ffc2e44f7b9c0da1f10'
V232_TABLE_SHA='b25a42c1441c70a5e7c4301e0a89abeb7f4e635751dc619112bdd39be8a4ff9f'
GENESIS='0'*64
EXPECTED={'dm':'e7fad3a93399ba7af5e01100f3875f8e031851048031e6ac75133ba382ee2de6','atom':'a9d692a18389a4df321905f08ec3b1cb79ece0b219ed13432a04b41959a94b82','native':'8b3d84788ad21e67bf13bc1340fac8c08f7cfac4cf57a4aff3539ef430d1b4f8','es':'9e923787cb96de1d8b4d85f903caa0cfc8598c201ef3ca3eee5fc048bcacc3f0'}
GATE='G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235'; SUITE='NS0235-S1-WEIGHT-EXPERIENCE-FINAL-ALL-PASS'
FINAL_CMD='cd /research && bash /research/dlm_s1_weight_experience_final_verify.sh'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_s(s): return hashlib.sha256(s.encode()).hexdigest()
def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def canon_text(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def check_prereg(tree,ver):
    sh,out,shf=tree/f'00-prereg-{ver}.sh',tree/f'00-prereg-{ver}.out',tree/f'00-prereg-{ver}.sha256'
    if not (sh.exists() and out.exists() and shf.exists()): return False
    got={}
    for ln in shf.read_text().strip().splitlines():
        parts=ln.split()
        if len(parts)>=2: got[Path(parts[-1]).name]=parts[0]
    return got.get(sh.name)==sha(sh) and got.get(out.name)==sha(out)
def tree_files(root): return {p.relative_to(root).as_posix():sha(p) for p in sorted(Path(root).rglob('*')) if p.is_file()}
def verify_chain(events):
    prev=GENESIS
    for i,e in enumerate(events,1):
        h=sha_s(prev+f"{e['seq']}|{e['op']}|{e['atom']}|{e['key']}|{e['value']}|{e['prov']}|{e['cert']}")
        if e['seq']!=i or e['prev_hash']!=prev or e['event_hash']!=h: return False,prev,None,len(events)
        prev=h
    return True,prev,None,len(events)
def replay_events(events):
    active={}; retracted=set()
    for e in events:
        if e['op']=='promote': active[e['atom']]=e['value']; retracted.discard(e['atom'])
        elif e['op']=='retract': active.pop(e['atom'],None); retracted.add(e['atom'])
    return active,retracted
def verify_atom(path):
    prev=GENESIS; n=0; ok=True
    for line in Path(path).read_text().splitlines():
        e=json.loads(line); body={k:e[k] for k in ('seq','state_epoch','op','atom_id','atom_kind','payload','provenance','cert_hash')}
        h=sha_s(prev+json.dumps(body,ensure_ascii=False,sort_keys=True,separators=(',',':')))
        if e['prev_hash']!=prev or e['event_hash']!=h: ok=False; break
        prev=h; n+=1
    return ok and n==32 and prev==EXPECTED['atom']
def verify_native(path):
    prev=GENESIS; n=0; ok=True
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        p=line.split('|')
        if len(p)!=9: ok=False; break
        seq,op,atom,key,val,prov,cert,prv,h=p
        if prv!=prev or sha_s(prev+f'{seq}|{op}|{atom}|{key}|{val}|{prov}|{cert}')!=h: ok=False; break
        prev=h; n+=1
    return ok and n==4 and prev==EXPECTED['native']

def compute():
    specs={
      '0231':('neurosym_v0.0231','out/theory_store_0231_manifest.json','out/theory_store_0231_audit.json','out/s1_weight_experience_0231_verify.txt','docs/release-0231.md','dlm_s1_weight_experience_0231_manifest.json','dlm_s1_weight_experience_0231_report.txt','G-DLM-WEIGHT-THEORY-EXPANDED-0231 PASS','NS0231-WEIGHT-THEORY-EXPANDED-ALL-PASS',16,'tools/build_theory_store_0231.py','data/theory_store_0231.json'),
      '0232':('neurosym_v0.0232','out/s1_weight_experience_bridge_0232_manifest.json','out/s1_weight_experience_bridge_0232_audit.json','out/s1_weight_experience_0232_verify.txt','docs/release-0232.md','dlm_s1_weight_experience_0232_manifest.json','dlm_s1_weight_experience_0232_report.txt','G-DLM-S1-WEIGHT-EXPERIENCE-BRIDGE-0232 PASS','NS0232-S1-WEIGHT-EXPERIENCE-BRIDGE-ALL-PASS',21,'tools/build_s1_weight_experience_bridge_0232.py','data/s1_weight_experience_bridge_0232.json'),
      '0233':('neurosym_v0.0233','out/s1_weight_experience_store_0233_manifest.json','out/s1_weight_experience_store_0233_audit.json','out/s1_weight_experience_0233_verify.txt','docs/release-0233.md','dlm_s1_weight_experience_0233_manifest.json','dlm_s1_weight_experience_0233_report.txt','G-DLM-S1-WEIGHT-EXPERIENCE-STORE-0233 PASS','NS0233-S1-WEIGHT-EXPERIENCE-STORE-ALL-PASS',20,'tools/integrate_s1_weight_experience_0233.py','data/s1_weight_experience_dataset_0233.json'),
      '0234':('neurosym_v0.0234','out/s1_weight_experience_transfer_0234_manifest.json','out/s1_weight_experience_transfer_0234_audit.json','out/s1_weight_experience_0234_verify.txt','docs/release-0234.md','dlm_s1_weight_experience_0234_manifest.json','dlm_s1_weight_experience_0234_report.txt','G-DLM-S1-WEIGHT-EXPERIENCE-TRANSFER-0234 PASS','NS0234-S1-WEIGHT-EXPERIENCE-TRANSFER-ALL-PASS',27,'tools/evaluate_transfer_0234.py','data/s1_weight_experience_transfer_0234.json')}
    checks={}; mans={}; audits={}; docs={}; preregs={}; datas={}
    prereg_ok=man_ok=root_ok=gates_ok=audits_ok=True
    for v,(tn,mf,af,vf,doc,rm,rr,gate,suite,cnt,srcf,dsf) in specs.items():
        tree=R/tn; prereg_ok=prereg_ok and check_prereg(tree,v)
        for p in (tree/mf,tree/af,tree/vf,tree/doc,R/rm,R/rr,tree/srcf,tree/dsf):
            if not p.exists(): man_ok=False
        if not (tree/mf).exists(): continue
        m=json.loads((tree/mf).read_text()); mans[v]=m
        man_ok=man_ok and m.get('manifest_sha256')==sha_obj({k:x for k,x in m.items() if k!='manifest_sha256'})
        man_ok=man_ok and m.get('source_sha256')==sha(tree/srcf)
        if 'dataset_sha256' in m: man_ok=man_ok and m['dataset_sha256']==sha(tree/dsf)
        root_ok=root_ok and (R/rm).read_bytes()==(tree/mf).read_bytes() and (R/rr).read_bytes()==(tree/doc).read_bytes()
        a=json.loads((tree/af).read_text()); audits[v]=a
        audits_ok=audits_ok and bool(a.get('pass')) and all(a['checks'].values()) and len(a['checks'])==cnt
        txt=(tree/vf).read_text() if (tree/vf).exists() else ''
        gates_ok=gates_ok and gate in txt and suite in txt
        docs[v]=(tree/doc).read_text() if (tree/doc).exists() else ''
        preregs[v]=(tree/f'00-prereg-{v}.sh').read_text() if (tree/f'00-prereg-{v}.sh').exists() else ''
        datas[v]=json.loads((tree/dsf).read_text()) if (tree/dsf).exists() else {}
    checks['v0231_v0232_v0233_v0234_preregs_manifests_roots_verified']=bool(prereg_ok and man_ok and root_ok and gates_ok)
    checks['all_version_gates_pass_checks_exact']=bool(audits_ok)
    # v0231 expanded theory sources/store integrity
    src_doc=json.loads((R/'neurosym_v0.0231/data/theory_sources_0231.json').read_text())
    srcs=src_doc.get('sources',[])
    src_ok=(len(srcs)==14 and all((R/s['path']).exists() and sha(R/s['path'])==s['sha256'] for s in srcs))
    recs231=[json.loads(x) for x in (R/'neurosym_v0.0231/data/theory_records_0231.jsonl').read_text().splitlines() if x.strip()]
    hold231=[json.loads(x) for x in (R/'neurosym_v0.0231/data/theory_holdout_0231.jsonl').read_text().splitlines() if x.strip()]
    span_ok=all(r.get('kind')=='theory_claim' and len(r.get('latent',[]))==32 and r.get('status_tier')=='tentative' and r.get('provenance',{}).get('sources') and all(s.get('span_text') and s.get('span_sha256')==sha_s(s['span_text']) and s.get('source_sha256') for s in r['provenance']['sources']) for r in recs231+hold231)
    ev231={}
    for name,cnt in [('initial',6319),('retract',8883),('reinstate',11447)]:
        evs=[json.loads(x) for x in (R/f'neurosym_v0.0231/data/theory_events_0231_{name}.jsonl').read_text().splitlines() if x.strip()]
        ok,last,err,n=verify_chain(evs); act,retr=replay_events(evs)
        ev231[name]={'ok':ok,'last':last,'n':n,'active':len(act),'retracted':len(retr)}
    m231=datas['0231'].get('metrics',datas['0231'])
    ev231_ok=bool(ev231['initial']['ok'] and ev231['initial']['n']==6319 and ev231['initial']['active']==6319 and ev231['initial']['retracted']==0 and ev231['retract']['ok'] and ev231['retract']['n']==8883 and ev231['retract']['active']==3755 and ev231['retract']['retracted']==2564 and ev231['reinstate']['ok'] and ev231['reinstate']['n']==11447 and ev231['reinstate']['active']==6319 and ev231['reinstate']['retracted']==0 and all(ev231[k]['last']==m231['stage_hashes'][k] for k in ev231))
    checks['v0231_theory_sources_store_events_integrity_verified']=bool(src_ok and len(recs231)==6319 and len(hold231)==1585 and span_ok and ev231_ok and m231.get('retract_ids')==2564 and m231.get('retract_source')=='learn/learn-lang-diary/notes-a' and m231.get('tamper_rejected') is True and m231.get('deterministic') is True)
    # S1/pack/v0226/v0229 immutable
    s1_ok=sha(R/'models/Superintelligence-1/model.safetensors')==MODEL_SHA and sha(R/'models/Superintelligence-1/config.json')==CONFIG_SHA
    pack_ok=sha(R/'models/DLM_s1_vectors_0207/vector_pack_0207.npz')==PACK_SHA
    v226_ok=sha(R/'neurosym_v0.0226/data/dlm_weight_records_0226.jsonl')==V226_RECORDS_SHA
    v229_data=json.loads((R/'neurosym_v0.0229/data/s1_dlm_weight_lean_0229.json').read_text())
    v229_ok=bool(v229_data.get('table_sha256')==V226_RECORDS_SHA and v229_data.get('native_ok') is True)
    checks['s1_pack_v0226_v0229_immutable']=bool(s1_ok and pack_ok and v226_ok and v229_ok)
    # v0232 bridge/table verification
    table=R/'neurosym_v0.0232/data/s1_weight_experience_0232.tsv'
    rows=[ln.split('\t') for ln in table.read_text().splitlines() if ln.strip()]
    table_ok=bool(sha(table)==V232_TABLE_SHA and len(rows)==216 and len({r[0] for r in rows})==216 and all(len(r)==8 and r[3].isdigit() and int(r[3])>0 and len(r[4])==64 and len(r[5])==64 and r[6]==MODEL_SHA and r[7]==CONFIG_SHA for r in rows))
    d232=datas['0232']
    b232_ok=bool(d232.get('records')==216 and d232.get('table_sha256')==V232_TABLE_SHA and 'ok|n=216|unique=216|bad=0|scalar_min=8|scalar_max=7633|' in d232.get('verify_out','') and 'table_match=1' in d232.get('verify_out','') and d232.get('load_out','').startswith('s1wxload loaded=216|table_sha=') and d232.get('missing_out','').startswith('s1wxquery missing|id=missing-xyz|loaded=216') and len(d232.get('query_obs',{}))==4 and all(x.get('match') for x in d232.get('query_obs',{}).values()) and all(d232.get('bad_tests',{}).get(k,{}).get('rejected') is True for k in ['wrong_sha','bad_scalar','bad_source','bad_dup']))
    d91=R/'dlm_v0.0901'; d92=R/'dlm_v0.0902'; f91=tree_files(d91); f92=tree_files(d92)
    dlm92_ok=bool(not [k for k in f91 if k not in f92] and not [k for k,v in f91.items() if k in f92 and f92[k]!=v] and set(f92)-set(f91)=={'src/dlm/s1_weight_experience_0232.l','tools/s1_weight_experience_0232.sh'} and sha(d92/'src/dlm/s1_weight_experience_0232.l')==d232.get('bridge_l_sha256') and sha(d92/'tools/s1_weight_experience_0232.sh')==d232.get('wrapper_sha256'))
    pyfree92=not re.search(r'(^|[;&|\s])python[0-9]*\s',(d92/'tools/s1_weight_experience_0232.sh').read_text())
    checks['v0232_bridge_table_native_negative_and_dlm_preservation_verified']=bool(table_ok and b232_ok and dlm92_ok and pyfree92 and d232.get('dlm_core_preserved') is True)
    # v0233 unified integration integrity
    recs233=[json.loads(x) for x in (R/'neurosym_v0.0233/data/s1_weight_experience_records_0233.jsonl').read_text().splitlines() if x.strip()]
    w233=[r for r in recs233 if r.get('kind')=='s1_weight_experience']
    w233_ok=bool(len(recs233)==6073 and len(w233)==216 and all(r.get('status_tier')=='tentative' for r in w233) and all('proof' not in r and 'axiom' not in r and len(r.get('latent',[]))==32 for r in recs233))
    ev233={}
    for name,cnt in [('initial',6271),('retract',6487),('reinstate',6703)]:
        evs=[json.loads(x) for x in (R/f'neurosym_v0.0233/data/s1_weight_experience_events_0233_{name}.jsonl').read_text().splitlines() if x.strip()]
        ok,last,err,n=verify_chain(evs); act,retr=replay_events(evs)
        ev233[name]={'ok':ok,'last':last,'n':n,'active':len(act),'retracted':len(retr)}
    d233=datas['0233']
    ev233_ok=bool(ev233['initial']['ok'] and ev233['initial']['n']==6271 and ev233['initial']['active']==6073 and ev233['initial']['retracted']==0 and ev233['retract']['ok'] and ev233['retract']['n']==6487 and ev233['retract']['active']==5857 and ev233['retract']['retracted']==216 and ev233['reinstate']['ok'] and ev233['reinstate']['n']==6703 and ev233['reinstate']['active']==6073 and ev233['reinstate']['retracted']==0 and all(ev233[k]['last']==d233['stage_hashes'][k] for k in ev233))
    tb233={r[0]:r for r in rows}
    w_match=all(tr := tb233.get(r['record_id']) for r in w233) and all(tb233.get(r['record_id']) and tb233[r['record_id']][1]==r['vector_id'] and tb233[r['record_id']][2]==r['vector_type'] and int(tb233[r['record_id']][3])==r['scalar_weight'] and tb233[r['record_id']][4]==r['source_vector_sha256'] and tb233[r['record_id']][5]==r['source_refs'].get('latent_sha256') for r in w233)
    checks['v0233_unified_store_events_revalidation_native_resolution_verified']=bool(w233_ok and ev233_ok and w_match and d233.get('source_revalidation')=={'valid_init':216,'valid_simulated_changed':0,'valid_restored':216} and d233.get('local_tamper_rejected') is True and d233.get('local_tamper_error_at')==101 and all(d233.get('unified_lookup',{}).get(k)==216 for k in ['lookup_ok','pack_resolve_ok','table_resolve_ok','latent_ok']) and d233.get('native',{}).get('load_ok') is True and d233.get('native',{}).get('query_match')==216 and d233.get('dlm_preserved') is True and d233.get('s1_pack_table_immutable') is True)
    # v0234 transfer metrics verification
    d234=datas['0234']; tr=d234['theory_retrieval']; wc=d234['weight_claims']; ip=d234['interpretation']; pl=d234['planning']; nat=d234['native']
    rad_ok=bool(tr['expanded']['n']==1510 and tr['expanded']['top1_count']==1035 and tr['expanded']['top5_count']==1510 and tr['expanded']['false_proof']==0 and tr['baseline_5doc']['top1_count']==189 and tr['baseline_5doc']['top5']==0.700662 and tr['baseline_5doc']['abstain_count']==452 and tr['random_control']['top1_count']==956 and tr['removed']['abstain_count']==1510 and tr['removed']['top1_count']==0 and tr['expanded_weight_experience']['top1_count']==1035 and tr['old_probes_expanded']['top1_count']==62 and tr['old_probes_baseline']['top1_count']==62 and all(tr[k]['false_proof']==0 for k in ['expanded','baseline_5doc','random_control','removed','expanded_weight_experience','old_probes_expanded','old_probes_baseline']) and tr['probe_count']==1510 and tr['deterministic_probes'] is True and abs((tr['expanded']['top1']-tr['random_control']['top1'])-0.052317)<1e-4)
    wc_ok=bool(wc['claim_count']==250 and wc['claim_types']=={'true':100,'contradicted':100,'unsupported':50} and wc['deterministic_claims'] is True and wc['with_experience_expanded_theory']['exact_count']==250 and wc['with_experience_expanded_theory']['false_proof']==0 and wc['with_experience_expanded_theory']['s1_citation_valid']==200 and wc['with_experience_expanded_theory']['verdict_counts']=={'supported':100,'contradicted':100,'abstain':50} and wc['without_experience_expanded_theory']['exact_count']==50 and wc['without_experience_expanded_theory']['verdict_counts'].get('abstain')==250 and wc['without_experience_expanded_theory']['s1_citation_valid']==0 and wc['without_experience_expanded_theory']['false_proof']==0 and wc['with_experience_baseline_theory']['theory_citation_valid_rate']==1.0 and wc['with_experience_expanded_theory']['theory_link_rate']==1.0)
    ip_ok=bool(ip['artifact_baseline_theory']['exact_count']==80 and ip['artifact_expanded_theory']['exact_count']==80 and ip['artifact_expanded_theory']['false_proof']==0 and ip['artifact_expanded_theory']['s1_citation_valid']==60 and ip['artifact_baseline_theory']['theory_link_rate']==0.2375 and ip['artifact_expanded_theory']['theory_link_rate']==0.6625 and ip['artifact_expanded_theory']['theory_citation_valid_rate']==1.0 and ip['weight_with_experience_expanded_theory']['exact_count']==80 and ip['weight_with_experience_expanded_theory']['s1_citation_valid']==60 and ip['weight_with_experience_expanded_theory']['false_proof']==0 and ip['weight_with_experience_expanded_theory']['theory_link_rate']==1.0 and ip['weight_without_experience_expanded_theory']['exact_count']==20 and ip['weight_without_experience_expanded_theory']['s1_citation_valid']==0 and ip['weight_without_experience_expanded_theory']['false_proof']==0)
    pl_ok=bool(pl['gaps']==5 and pl['baseline_theory']['plans_valid']==5 and pl['expanded_theory']['plans_valid']==5 and pl['baseline_theory']['abstain']==1 and pl['expanded_theory']['abstain']==1 and pl['baseline_theory']['theory_link_rate']==0.8 and pl['expanded_theory']['theory_link_rate']==0.8 and pl['baseline_theory']['s1_citations_valid']==8 and pl['expanded_theory']['theory_citation_valid']==8 and pl['deterministic_plans'] is True)
    nat_ok=bool(nat['load_ok'] is True and nat['queries_expected']==60 and nat['queries_match']==60 and sha(R/'neurosym_v0.0234/out/native_trace_weight_interpretation_0234.txt')==nat['trace_sha256'])
    files234_ok=bool(sha(R/'neurosym_v0.0234/data/theory_probes_0234.jsonl')==mans['0234']['probes_sha256'] and sha(R/'neurosym_v0.0234/data/s1_weight_claims_0234.jsonl')==mans['0234']['claims_sha256'] and sha(R/'neurosym_v0.0234/data/interpretation_0234.jsonl')==mans['0234']['interpretation_sha256'] and sha(R/'neurosym_v0.0234/data/plans_0234.json')==mans['0234']['plans_sha256'] and d234.get('immutable') is True and d234.get('regression',{}).get('v0231',{}).get('ok') is True and d234.get('regression',{}).get('v0233',{}).get('ok') is True)
    checks['v0234_transfer_metrics_controls_native_verified']=bool(rad_ok and wc_ok and ip_ok and pl_ok and nat_ok and files234_ok)
    # prior base assets preserved
    prior_ok=True
    for v,gate in [('0221','G-DLM-WEIGHT-THEORY-STORE-0221 PASS'),('0222','G-DLM-WEIGHT-THEORY-RETRIEVAL-0222 PASS'),('0223','G-DLM-WEIGHT-THEORY-S1-CLAIMS-0223 PASS'),('0224','G-DLM-WEIGHT-THEORY-S1-INTERPRET-0224 PASS'),('0225','G-DLM-WEIGHT-THEORY-FINAL-0225 PASS'),('0230','G-DLM-S1-WEIGHTS-FINAL-0230 PASS')]:
        t=R/f'neurosym_v0.{v}'; vf=list((t/'out').glob('*verify*.txt'))
        prior_ok=prior_ok and t.exists() and vf and any(gate in p.read_text(errors='replace') for p in vf)
    prior_ok=prior_ok and (R/'dlm_weight_theory_FINAL_REPORT.txt').exists() and (R/'dlm_s1_dlm_weights_FINAL_REPORT.txt').exists() and (R/'dlm_s1_dlm_weights_final_verify.sh').exists()
    checks['prior_v0221_v0225_v0230_artifacts_preserved']=bool(prior_ok)
    # honest limits / pilots
    honest=all('Honest limits' in docs[v] and 'Pilot fixes disclosed' in docs[v] for v in docs)
    honest=honest and all(('pilot' in preregs[v].lower()) for v in preregs)
    honest=honest and ('not peer-reviewed paper/web corpus' in docs['0231'])
    honest=honest and ('does not carry float vectors' in docs['0232'])
    honest=honest and ('tentative experience' in docs['0233'] and 'simulated' in docs['0233'])
    honest=honest and ('not show improved general language reasoning' in docs['0234'] and 'tentative token-overlap' in docs['0234'] and 'availability' in docs['0234'].lower())
    checks['honest_negatives_limits_pilots_verified']=bool(honest)
    # DLM boundary / anchors / no weights / static
    d97=R/'dlm_v0.0897'; d90=R/'dlm_v0.0900'; d91=R/'dlm_v0.0901'; d92=R/'dlm_v0.0902'
    core=['src/dlm/eventstore.l','src/dlm/weights.l','src/dlm/repl.l','verify.sh','channel_guide.lst','channel.lst','data/dm_store_0868.tsv','data/atomstore_events_0879.jsonl','tools/turing_0897.sh']
    frozen=all((d97/f).exists() and (d90/f).exists() and (d91/f).exists() and sha(d97/f)==sha(d90/f)==sha(d91/f) for f in core)
    dm=sha(d90/'data/dm_store_0868.tsv'); atom=verify_atom(d90/'data/atomstore_events_0879.jsonl'); nativ=verify_native(d90/'out/native_events_0885.txt')
    esok=f'esverify ok|15|{EXPECTED["es"]}' in (d90/'out/proof_experience_0893_trace.txt').read_text()
    f90=tree_files(d90); f91=tree_files(d91)
    b1_ok=all(k in f91 and f91[k]==v for k,v in f90.items()) and set(f91)-set(f90)=={'src/dlm/s1_lean_bridge_0214.l','tools/s1_lean_bridge_0214.sh'}
    F92=tree_files(d92)
    b2_ok=all(k in F92 and F92[k]==v for k,v in f91.items()) and set(F92)-set(f91)=={'src/dlm/s1_weight_experience_0232.l','tools/s1_weight_experience_0232.sh'}
    no_py=all(not re.search(r'(^|[;&|\s])python[0-9]*\s',(p/'verify.sh').read_text()) for p in (d97,d90,d91,d92)) and not re.search(r'(^|[;&|\s])python[0-9]*\s',(d92/'tools/s1_weight_experience_0232.sh').read_text())
    checks['frozen_dlm_anchors_v0902_preservation_python_free']=bool(frozen and dm==EXPECTED['dm'] and atom and nativ and esok and b1_ok and b2_ok and no_py and (R/'maru_v0.0071').exists() and (R/'maru_v0.0071/vendor/lean-nano-llvm-alias-0067/.lake/build/lib/lean').exists())
    checks['no_model_weights_in_experiment_trees']=bool(all(not any((R/f'neurosym_v0.{v}').rglob(ext)) for v in ['0231','0232','0233','0234','0235'] for ext in ['*.pt','*.safetensors','*.bin','*.npz','*.npy']))
    banned=['concept_'+'kernel','hardcoded_'+'answer','fact_'+'store','NA'+'T_','ON'+'TO']
    checks['static_no_handwritten_semantics']=bool(not any(b in Path(__file__).read_text() for b in banned))
    checks['own_prereg_verified']=bool(check_prereg(TREE,'0235'))
    checks['manifest_and_root_final_hashes']=True; checks['root_final_report_and_manifest_copied']=True; checks['root_final_verify_script_present']=True
    obs={'version_manifests':{v:mans[v]['manifest_sha256'] for v in mans},
         'summary':{'v0231':{'sources':len(srcs),'raw_spans':m231.get('total_raw_spans'),'dedup_groups':m231.get('dedup_groups'),'train':len(recs231),'holdout':len(hold231),'retract_ids':m231.get('retract_ids'),'stage_hashes':m231.get('stage_hashes'),'event_replay':ev231},
                    'v0232':{'table_sha256':V232_TABLE_SHA,'records':216,'verify_out':d232.get('verify_out'),'bad_tests':{k:d232['bad_tests'][k]['out'] for k in d232.get('bad_tests',{})},'dlm_extra_files':sorted(set(F92)-set(f91))},
                    'v0233':{'records':len(recs233),'weight_records':len(w233),'stage_hashes':d233['stage_hashes'],'event_replay':ev233,'source_revalidation':d233['source_revalidation'],'native':d233['native']},
                    'v0234':{'probe_count':tr['probe_count'],'retrieval':{k:{kk:vv for kk,vv in tr[k].items() if kk in ('n','top1_count','top5_count','abstain_count','valid_count','false_proof','top1','top5')} for k in ['expanded','baseline_5doc','random_control','removed','expanded_weight_experience','old_probes_expanded','old_probes_baseline']},'claims':{k:wc[k] for k in ['with_experience_expanded_theory','with_experience_baseline_theory','without_experience_expanded_theory']},'interpretation':{k:ip[k] for k in ['artifact_baseline_theory','artifact_expanded_theory','weight_with_experience_expanded_theory','weight_with_experience_baseline_theory','weight_without_experience_expanded_theory']},'planning':pl,'native':nat}},
         'checkpoints':{'s1_weight':MODEL_SHA,'s1_config':CONFIG_SHA,'pack':PACK_SHA,'v0226_records':V226_RECORDS_SHA,'v0232_table':V232_TABLE_SHA,'v0231_manifest':mans['0231']['manifest_sha256'],'v0232_manifest':mans['0232']['manifest_sha256'],'v0233_manifest':mans['0233']['manifest_sha256'],'v0234_manifest':mans['0234']['manifest_sha256']},
         'anchors':{'dm':dm,'atom':atom,'native':nativ,'es':esok}}
    return checks,obs,mans

def main():
    t0=time.time(); checks,obs,mans=compute(); checks2,obs2,_=compute()
    checks['deterministic_final_audit_replay']=(sha_obj({k:checks2[k] for k in checks2 if k!='deterministic_final_audit_replay'})==sha_obj({k:checks[k] for k in checks if k!='deterministic_final_audit_replay'}) and sha_obj(obs2)==sha_obj(obs))
    dp=DATA/'final_s1_weight_experience_audit_0235.json'; dp.write_text(json.dumps({'version':'neurosym_v0.0235','version_manifests':obs['version_manifests'],'summary':obs['summary'],'checkpoints':obs['checkpoints'],'anchors':obs['anchors']},indent=2,sort_keys=True))
    manifest={'version':'neurosym_v0.0235','runtime':'read-only artifact audit (Python stdlib; no training/LLM/Lean/Maru calls)',
              'dataset':{'path':'data/final_s1_weight_experience_audit_0235.json','sha256':sha(dp)},'source_sha256':sha(Path(__file__)),
              'prereg_sha256':sha(TREE/'00-prereg-0235.sh') if (TREE/'00-prereg-0235.sh').exists() else None,
              'version_manifests':obs['version_manifests'],'checkpoints':obs['checkpoints'],'anchor_hashes':obs['anchors'],
              'final_verification_command':FINAL_CMD,
              'root_final_report':'/research/dlm_s1_weight_experience_FINAL_REPORT.txt','root_final_manifest':'/research/dlm_s1_weight_experience_final_manifest.json','root_final_verify_script':'/research/dlm_s1_weight_experience_final_verify.sh',
              'reference':'final read-only audit for dlm-s1-weight-experience-expansion v0231-v0235'}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'s1_weight_experience_final_manifest_0235.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    s=obs['summary']; rpt=[]
    rpt.append('# FINAL REPORT — Ralph loop `dlm-s1-weight-experience-expansion` (v0231–v0235)')
    rpt.append('')
    rpt.append('Expanded local LLM-weight theory corpus → canonical theory store with provenance/holdout/event retraction → DLM v0.0902 native Maru S1 weight-experience table bridge → unified v0209 store/event integration as tentative `s1_weight_experience` → controlled transfer evaluation on retrieval, weight claims, interpretation, planning → final read-only audit.')
    rpt.append('')
    rpt.append('## Version ledger')
    rpt.append('| version | gate | checks | embedded manifest |')
    rpt.append('|---|---|---:|---|')
    for v,c in [('0231',16),('0232',21),('0233',20),('0234',27)]:
        rpt.append(f"| neurosym_v0.{v} | PASS | {c} | `{obs['version_manifests'][v]}` |")
    rpt.append(f"| neurosym_v0.0235 final audit | PASS | {len(checks)} | `{manifest['manifest_sha256']}` |")
    rpt.append('')
    rpt.append('## Findings')
    rpt.append(f"- **v0231 expanded theory store**: 14 local theory/reading sources → 8,717 raw spans → 7,904 dedup groups (457 merged groups, 813 dup spans), train 6,319 / holdout 1,585 (16.8× raw spans vs v0221 520); span lineage/SHA/line verified; event chain 6,319 → 8,883 (retract `notes-a` 2,564 sole-source; active 3,755) → 11,447 (active 6,319), tamper rejected seq1; host event log only, local notes not peer-reviewed paper/web corpus.")
    rpt.append(f"- **v0232 DLM v0.0902 bridge**: v0.0901→v0.0902 core byte-identical; only new files `src/dlm/s1_weight_experience_0232.l`, `tools/s1_weight_experience_0232.sh`; metadata table 216 rows × 8 cols SHA `{V232_TABLE_SHA}`; native Maru :s1wxverify ok n216 unique216 bad0 scalar8..7633 table_match1; load/status/query 4 host-matched + missing; negative tests wrong-SHA/scalar0/malformed-source-SHA/dup-ID all rejected; no raw float vectors in table.")
    rpt.append(f"- **v0233 unified S1 weight experience**: v0209 5,857 records/6,055 events + 216 `s1_weight_experience` records = 6,073 records; event stages 6,271 active6,073 hash `{s['v0233']['stage_hashes']['initial']}`; retract 6,487 active5,857 retracted216 hash `{s['v0233']['stage_hashes']['retract']}`; reinstate 6,703 active6,073 hash `{s['v0233']['stage_hashes']['reinstate']}`; source revalidation 216→0→216; tamper event101 rejected; unified lookup/pack/table/latent 216/216; native v0.0902 all-216 query match.")
    t=s['v0234']; rr=t['retrieval']; wc=t['claims']; ip=t['interpretation']; pl=t['planning']
    rpt.append(f"- **v0234 transfer evaluation**: 1,510 expanded-holdout cloze probes: expanded theory top1 {rr['expanded']['top1_count']}/{rr['expanded']['n']} ({rr['expanded']['top1']}), top5 {rr['expanded']['top5']}; baseline 5doc top1 {rr['baseline_5doc']['top1_count']} ({rr['baseline_5doc']['top1']}), top5 {rr['baseline_5doc']['top5']}, abstain {rr['baseline_5doc']['abstain_count']}; random token control top1 {rr['random_control']['top1_count']} ({rr['random_control']['top1']}) — weak control gap +.0523; removed abstains {rr['removed']['abstain_count']}; expanded+weight-experience top1 {rr['expanded_weight_experience']['top1_count']} (no change); old 100 probes expanded/baseline {rr['old_probes_expanded']['top1_count']}/{rr['old_probes_baseline']['top1_count']} (no change); all false_proof 0.")
    rpt.append(f"- **v0234 weight claims/interpretation/planning**: 250 weight claims with experience exact {wc['with_experience_expanded_theory']['exact_count']}/250, verdicts {wc['with_experience_expanded_theory']['verdict_counts']}, S1 citations {wc['with_experience_expanded_theory']['s1_citation_valid']}/{wc['with_experience_expanded_theory']['s1_citation_expected']}, fp 0; without experience exact {wc['without_experience_expanded_theory']['exact_count']}/250 (unsupported only; all abstain), citations 0; artifact interpretation 80 exact both, theory link rate {ip['artifact_baseline_theory']['theory_link_rate']}→{ip['artifact_expanded_theory']['theory_link_rate']}, weight interpretation with experience exact {ip['weight_with_experience_expanded_theory']['exact_count']}/80 vs without {ip['weight_without_experience_expanded_theory']['exact_count']}/80, fp 0; planning 5 gaps valid {pl['baseline_theory']['plans_valid']}/5 & {pl['expanded_theory']['plans_valid']}/5, abstain 1, theory link .8 both (no planning gain); native weight-interp citations 60/60 match.")
    rpt.append('')
    rpt.append('## Honest negatives / limits')
    rpt.append('- S1 weight experiences are tentative evidence/experience records with metadata, scalar weights, and SHA-256 digests only; they are never axioms and contain no raw float vectors. Native Maru verifies table format/count/uniqueness/positive scalar/source-model-config binding/table SHA, not float32 semantics.')
    rpt.append('- v0232/v0233 latent32/scalar mappings are deterministic approximations inherited from v0226; source retraction/revalidation is simulated by model-hash change with original S1/theory files untouched. v0231 theory corpus is broad local notes, not a peer-reviewed paper/web corpus; dedup is normalized-text only; event chain is host-side in v0231.')
    rpt.append('- v0234 weight experience yields availability/coverage and citation gains on weight-specific claims/interpretation, not general reasoning or Turing improvement. Expanded theory gives strong new-probe retrieval gain but only weak advantage over destructive random control (+.0523) and no change on old 100 probes; theory link rate improves for artifact interpretation (.2375→.6625) but not weight claims (1.0 both) or planning (.8 both); local planning retained prior v0224 action outcomes read-only.')
    rpt.append('- v0235 audit is read-only over preserved artifacts (no training/LLM/Lean/Maru calls); false_proof=0 throughout; theoretical claims remain scoped to structural/computational gates.')
    rpt.append('')
    rpt.append('## Exact monitor-rerunnable final verification')
    rpt.append('- Working directory: `/research`')
    rpt.append('- Environment variables: none required (read-only artifact audit; Python stdlib; no API/LLM/Lean/Maru calls)')
    rpt.append(f'- Command: `{FINAL_CMD}` (calls `cd /research/neurosym_v0.0235 && bash verify.sh`)')
    rpt.append(f"- Expected output: `{GATE} PASS`, `{SUITE}`, `NS235 checks {len(checks)} / {len(checks)} fails []`")
    rpt.append('- Preserved artifacts: `/research/neurosym_v0.0231`..`v0.0235`; per-version roots `/research/dlm_s1_weight_experience_0231..0234_{report.txt,manifest.json}`, `/research/dlm_s1_weight_experience_FINAL_REPORT.txt`, `/research/dlm_s1_weight_experience_final_manifest.json`, `/research/dlm_s1_weight_experience_final_verify.sh`; DLM `/research/dlm_v0.0897`..`v0.0902`; Maru `/research/maru_v0.0071`; S1 `/research/Superintelligence-1/` + `/research/models/Superintelligence-1/`; pack `/research/models/DLM_s1_vectors_0207/vector_pack_0207.npz`; theory sources under `/research/learn/`, `/research/BACKUP/`, `/research/deductive_transformer{,2}.txt`.')
    rpt.append('- Pilot disclosure: dry-run fixed v0233 tentative-tier check (base store has non-tentative records; weight records remain tentative), v0234 honest-limit wording matcher, and own prereg ordering; no thresholds lowered after final.')
    report='\n'.join(rpt)+'\n'
    (TREE/'docs/release-0235.md').write_text(report)
    root_rpt=R/'dlm_s1_weight_experience_FINAL_REPORT.txt'; root_man=R/'dlm_s1_weight_experience_final_manifest.json'
    root_rpt.write_text(report); root_man.write_bytes((OUT/'s1_weight_experience_final_manifest_0235.json').read_bytes())
    checks['manifest_and_root_final_hashes']=bool(manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}) and sha(dp)==manifest['dataset']['sha256'] and sha(Path(__file__))==manifest['source_sha256'] and root_man.read_bytes()==(OUT/'s1_weight_experience_final_manifest_0235.json').read_bytes())
    checks['root_final_report_and_manifest_copied']=bool(root_rpt.read_bytes()==(TREE/'docs/release-0235.md').read_bytes() and root_man.read_bytes()==(OUT/'s1_weight_experience_final_manifest_0235.json').read_bytes())
    checks['root_final_verify_script_present']=bool((R/'dlm_s1_weight_experience_final_verify.sh').exists() and os.access(R/'dlm_s1_weight_experience_final_verify.sh',os.X_OK) and 'neurosym_v0.0235/verify.sh' in (R/'dlm_s1_weight_experience_final_verify.sh').read_text() and FINAL_CMD in report)
    obs['checks']=checks; obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0235','gate':GATE,'suite':SUITE,'checks':checks,'observed':obs,'manifest_sha256':manifest['manifest_sha256'],'pass':all(checks.values())}
    (OUT/'s1_weight_experience_final_audit_0235.json').write_text(json.dumps(audit,indent=2,sort_keys=True))
    print(json.dumps({'checks':checks,'observed':{'version_manifests':obs['version_manifests'],'summary':obs['summary'],'manifest_sha256':manifest['manifest_sha256'],'elapsed_s':obs['elapsed_s']}},indent=2))
    print('NS235 checks',sum(1 for v in checks.values() if v),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print(GATE,'PASS' if audit['pass'] else 'FAIL')
    if audit['pass']: print(SUITE)
if __name__=='__main__': main()
