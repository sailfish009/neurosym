#!/usr/bin/env python3
"""v0232: DLM v0.0902 version-up + native Maru S1 weight-experience table bridge.
Verifies v0901->v0902 core identity/new files only, builds provenance TSV from
v0226 216 records, runs native :s1wxverify/:s1wxload/:s1wxstatus/:s1wxquery,
negative hash/row/duplicate tamper tests, old regression v0230/v0231."""
import hashlib, json, re, subprocess, time
from pathlib import Path
R=Path('/research'); TREE=R/'neurosym_v0.0232'; DATA=TREE/'data'; OUT=TREE/'out'
DLM91=R/'dlm_v0.0901'; DLM92=R/'dlm_v0.0902'
V226=R/'neurosym_v0.0226'; V229=R/'neurosym_v0.0229'; V230=R/'neurosym_v0.0230'; V231=R/'neurosym_v0.0231'
S1=R/'models/Superintelligence-1'
MODEL_SHA='fcd6b1c215338698a8710b24d96a8b96a451256d57b976d3bfe78f9cfc595708'
CONFIG_SHA='7c6d8f4f7d3b3d53f1c570587bb13babf15324cc786ed1d89c4820b3d4e641d1'
PACK_SHA='9c11a51db2c07ed07cf24f46d89be586ca68b564916aeee7ff15609e323758c6'
V226_TABLE_SHA='26f1fe92c41e0a1bd77605e17f65dfb4326853c6d6816ffc2e44f7b9c0da1f10'
GATE='G-DLM-S1-WEIGHT-EXPERIENCE-BRIDGE-0232'; SUITE='NS0232-S1-WEIGHT-EXPERIENCE-BRIDGE-ALL-PASS'
NEW_FILES={'src/dlm/s1_weight_experience_0232.l','tools/s1_weight_experience_0232.sh'}
WRAPPER=DLM92/'tools/s1_weight_experience_0232.sh'; BRIDGE_L=DLM92/'src/dlm/s1_weight_experience_0232.l'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_s(s): return hashlib.sha256(s.encode()).hexdigest()
def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def tree_files(root):
    out={}
    for p in sorted(root.rglob('*')):
        if p.is_file(): out[p.relative_to(root).as_posix()]=sha(p)
    return out
def parse_trace(path):
    txt=Path(path).read_text(errors='replace') if Path(path).exists() else ''
    outs=[m.group(1) for m in re.finditer(r'@@CMD \(([^\n]*?)\)@@', txt)]
    return txt,outs
def run_bridge(cmdfile, trace):
    cmdfile=Path(cmdfile); trace=Path(trace)
    cp=subprocess.run(['bash',str(WRAPPER),str(cmdfile),str(trace)],capture_output=True,text=True,timeout=300)
    txt,outs=parse_trace(trace)
    return cp.returncode, txt, outs, trace

def main():
    t0=time.time()
    # prerequisites
    m231=json.loads((V231/'out/theory_store_0231_manifest.json').read_text())
    v231_ok=(m231.get('manifest_sha256')==sha_obj({k:v for k,v in m231.items() if k!='manifest_sha256'}) and 'G-DLM-WEIGHT-THEORY-EXPANDED-0231 PASS' in (V231/'out/s1_weight_experience_0231_verify.txt').read_text() and (V231/'out/s1_weight_experience_0231_verify.txt').exists())
    # v0226 records -> provenance table (metadata only; no vector values)
    recs=[json.loads(x) for x in (V226/'data/dlm_weight_records_0226.jsonl').read_text().splitlines() if x.strip()]
    records_ok=(len(recs)==216 and all(r.get('kind')=='s1_dlm_weight' and r.get('scalar_weight',0)>0 and r.get('source_model_hash')==MODEL_SHA and r.get('source_config_hash')==CONFIG_SHA and len(r.get('source_vector_sha256',''))==64 for r in recs))
    rows=[]; host_by_id={}
    for r in recs:
        lat_sha=sha_s(json.dumps(r['latent'],separators=(',',':'),ensure_ascii=False))
        row=[r['record_id'],r['vector_id'],r['vector_type'],str(r['scalar_weight']),r['source_vector_sha256'],lat_sha,r['source_model_hash'],r['source_config_hash']]
        rows.append(row); host_by_id[row[0]]=row
    rows.sort(key=lambda x:x[0])
    table_dp=DATA/'s1_weight_experience_0232.tsv'
    table_text='\n'.join('\t'.join(x) for x in rows)+'\n'
    table_dp.write_text(table_text)
    table_sha=sha(table_dp); table_lines=table_text.strip().splitlines()
    table_ok=(len(table_lines)==216 and len({ln.split('\t')[0] for ln in table_lines})==216 and all(len(ln.split('\t'))==8 for ln in table_lines))
    # bad tables
    bad_scalar_dp=DATA/'s1_weight_experience_0232_bad_scalar.tsv'
    bad_source_dp=DATA/'s1_weight_experience_0232_bad_source.tsv'
    bad_dup_dp=DATA/'s1_weight_experience_0232_bad_dup.tsv'
    br=[row[:] for row in rows]; br[0][3]='0'
    bad_scalar_dp.write_text('\n'.join('\t'.join(x) for x in br)+'\n')
    bs=[row[:] for row in rows]; bs[0][4]='z'*64
    bad_source_dp.write_text('\n'.join('\t'.join(x) for x in bs)+'\n')
    bd=[row[:] for row in rows]; bd[1][0]=bd[0][0]
    bad_dup_dp.write_text('\n'.join('\t'.join(x) for x in bd)+'\n')
    bad_shas={'wrong_sha':table_sha,'bad_scalar':sha(bad_scalar_dp),'bad_source':sha(bad_source_dp),'bad_dup':sha(bad_dup_dp)}
    # main native sequence
    token_id=next(r['record_id'] for r in recs if r['vector_type']=='token')
    query_ids=[next(r['record_id'] for r in recs if r['vector_id']=='head_l00_g0'), next(r['record_id'] for r in recs if r['vector_id']=='neuron_l19_n1365_gate'), token_id, sorted(host_by_id)[-1]]
    cmd_main=OUT/'cmd_main_0232.txt'
    cmds=[f':s1wxverify {table_dp} {table_sha} {MODEL_SHA} {CONFIG_SHA}',
          f':s1wxload {table_dp}', ':s1wxstatus']+[f':s1wxquery {q}' for q in query_ids]+[':s1wxquery missing-xyz']
    cmd_main.write_text('\n'.join(cmds)+'\n')
    rc_main,txt_main,outs_main,trace_main=run_bridge(cmd_main, OUT/'native_trace_main_0232.txt')
    main_ok=len(outs_main)==len(cmds)
    verify_out=outs_main[0] if len(outs_main)>0 else ''
    load_out=outs_main[1] if len(outs_main)>1 else ''
    status_out=outs_main[2] if len(outs_main)>2 else ''
    q_outs=outs_main[3:3+len(query_ids)] if len(outs_main)>=3+len(query_ids) else []
    missing_out=outs_main[-1] if len(outs_main)>=4+len(query_ids) else ''
    verify_ok=verify_out.startswith('s1wxverify ok|n=216|unique=216|bad=0|scalar_min=8|scalar_max=7633|') and f'table_sha={table_sha}|table_match=1' in verify_out
    load_ok=load_out.startswith('s1wxload loaded=216|table_sha=') and table_sha in load_out
    status_ok=status_out.startswith('s1wxstatus loaded=216|table_sha=') and table_sha in status_out
    queries_match=True; query_obs={}
    for q,o in zip(query_ids,q_outs):
        row=host_by_id[q]
        exp=f"s1wxquery ok|id={row[0]}|vector_id={row[1]}|type={row[2]}|scalar={row[3]}|source_sha={row[4]}|latent_sha={row[5]}|model_sha={row[6]}|config_sha={row[7]}|table_sha={table_sha}"
        query_obs[q]={'match':o==exp,'out':o}
        if o!=exp: queries_match=False
    missing_ok=missing_out.startswith('s1wxquery missing|id=missing-xyz|loaded=216')
    # negative native tests
    bads={}
    for name,dp,exp_sha in [('wrong_sha',table_dp,bad_shas['wrong_sha']),('bad_scalar',bad_scalar_dp,bad_shas['bad_scalar']),('bad_source',bad_source_dp,bad_shas['bad_source']),('bad_dup',bad_dup_dp,bad_shas['bad_dup'])]:
        cf=OUT/f'cmd_bad_{name}_0232.txt'; tf=OUT/f'native_trace_bad_{name}_0232.txt'
        # wrong_sha: valid table, wrong expected hash; others: tampered table with its own actual hash
        expected = ('0'*64) if name=='wrong_sha' else exp_sha
        cf.write_text(f':s1wxverify {dp} {expected} {MODEL_SHA} {CONFIG_SHA}\n')
        rc,txt,outs,tr=run_bridge(cf,tf)
        o=outs[-1] if outs else ''
        rejected=o.startswith('s1wxverify fail|')
        if name=='wrong_sha':
            rejected=rejected and 'bad=0' in o and 'table_match=0' in o
        else:
            m=re.search(r'bad=(\d+)',o); rejected=rejected and bool(m and int(m.group(1))>0)
        bads[name]={'rc':rc,'out':o,'rejected':bool(rejected),'trace_sha256':sha(tf) if tf.exists() else None}
    # DLM core preservation and new files only
    f91=tree_files(DLM91); f92=tree_files(DLM92)
    missing=[]; changed=[]
    for k,v in f91.items():
        if k not in f92: missing.append(k)
        elif f92[k]!=v: changed.append(k)
    extra=sorted(set(f92)-set(f91))
    core_ok=(not missing and not changed); only_new=(set(extra)==NEW_FILES)
    dlm_verify_pyfree=not re.search(r'(^|[;&|\s])python[0-9]*\s',(DLM92/'verify.sh').read_text())
    wrapper_pyfree=not re.search(r'(^|[;&|\s])python[0-9]*\s',WRAPPER.read_text())
    # immutability / prereq
    weight_ok=(sha(S1/'model.safetensors')==MODEL_SHA and sha(S1/'config.json')==CONFIG_SHA)
    pack_ok=(sha(R/'models/DLM_s1_vectors_0207/vector_pack_0207.npz')==PACK_SHA)
    v226_ok=(sha(V226/'data/dlm_weight_records_0226.jsonl')==V226_TABLE_SHA and 'G-DLM-S1-WEIGHTS-INTERFACE-0226 PASS' in (V226/'out/s1_dlm_weights_0226_verify.txt').read_text())
    v229_data=json.loads((V229/'data/s1_dlm_weight_lean_0229.json').read_text()) if (V229/'data/s1_dlm_weight_lean_0229.json').exists() else {}
    v229_ok=(v229_data.get('table_sha256')==V226_TABLE_SHA and v229_data.get('native_ok') is True and 'G-DLM-S1-WEIGHTS-LEAN-0229 PASS' in (V229/'out/s1_dlm_weights_0229_verify.txt').read_text())
    # old regression (independent gates)
    reg={}
    for name,tree,gatetext in [('v0230',V230,'G-DLM-S1-WEIGHTS-FINAL-0230 PASS'),('v0231',V231,'G-DLM-WEIGHT-THEORY-EXPANDED-0231 PASS')]:
        cp=subprocess.run(['bash','verify.sh'],cwd=str(tree),capture_output=True,text=True,timeout=900)
        reg[name]={'rc':cp.returncode,'ok':cp.returncode==0 and gatetext in cp.stdout,'tail':(cp.stdout+cp.stderr)[-300:]}
    reg_ok=all(x['ok'] for x in reg.values())
    # signed/no weights/static
    logs_hashed=all((OUT/f'native_trace_bad_{n}_0232.txt').exists() for n in ['wrong_sha','bad_scalar','bad_source','bad_dup']) and trace_main.exists()
    no_weights=not any(list(TREE.rglob(ext)) for ext in ['*.pt','*.safetensors','*.bin','*.npz','*.npy'])
    banned=['concept_'+'kernel','hardcoded_'+'answer','fact_'+'store','NA'+'T_','ON'+'TO']
    static_ok=not any(b in Path(__file__).read_text() or b in BRIDGE_L.read_text() for b in banned)
    data={'version':'neurosym_v0.0232','table_sha256':table_sha,'table_bytes':table_dp.stat().st_size,'records':216,
          'query_ids':query_ids,'query_obs':query_obs,'verify_out':verify_out,'load_out':load_out,'status_out':status_out,'missing_out':missing_out,
          'bad_tests':bads,'dlm_core_preserved':core_ok,'dlm_missing':missing,'dlm_changed':changed,'dlm_extra_files':extra,
          'dlm_only_new_bridge_files':only_new,'dlm_verify_python_free':dlm_verify_pyfree,'wrapper_python_free':wrapper_pyfree,
          's1_weight_config_immutable':weight_ok,'s1_pack_immutable':pack_ok,'v0226_ok':v226_ok,'v0229_ok':v229_ok,'prereq_v0231_ok':bool(v231_ok),
          'regression':reg,'trace_main_sha256':sha(trace_main) if trace_main.exists() else None,
          'bad_trace_sha256':{k:bads[k]['trace_sha256'] for k in bads},'bridge_l_sha256':sha(BRIDGE_L),'wrapper_sha256':sha(WRAPPER)}
    dp=DATA/'s1_weight_experience_bridge_0232.json'; dp.write_text(json.dumps(data,indent=2,sort_keys=True))
    manifest={'version':'neurosym_v0.0232','dataset_sha256':sha(dp),'source_sha256':sha(Path(__file__)),
              's1_weight_sha256':MODEL_SHA,'s1_config_sha256':CONFIG_SHA,'s1_pack_sha256':PACK_SHA,
              'v0226_table_sha256':V226_TABLE_SHA,'v0226_manifest_sha256':sha(V226/'out/s1_dlm_weights_0226_manifest.json'),
              'v0229_manifest_sha256':sha(V229/'out/s1_dlm_weight_lean_0229_manifest.json'),
              'v0231_manifest_sha256':m231['manifest_sha256'],
              'table_sha256':table_sha,'bridge_l_sha256':sha(BRIDGE_L),'wrapper_sha256':sha(WRAPPER),
              'dlm_v0902_new_files':extra,'reference':'DLM v0.0902 version-up with native Maru S1 weight-experience table load/query/status/verify + bad tamper rejection; core v0901 byte-identical'}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'s1_weight_experience_bridge_0232_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    lines=['# v0232 — DLM v0.0902 + native Maru S1 weight-experience table bridge','',
           f'- Gate `{GATE}`; suite `{SUITE}`',
           f'- DLM v0.0902 copied from v0.0901: core unchanged `{core_ok}` (missing {missing}, changed {changed}); extra files `{extra}`; only two new bridge files `{only_new}`',
           f'- Metadata table `{table_dp}`: 216 records, 8 columns (record_id/vector_id/type/scalar/source_sha/latent_sha/model_sha/config_sha), bytes {table_dp.stat().st_size}, SHA `{table_sha}`; no latent/vector values stored.',
           f'- Native Maru verify: `{verify_out}`',
           f'- Native load/status: `{load_out}` / `{status_out}`; queries matched host {queries_match} ({len(query_ids)} ids + missing {missing_ok})',
           f'- Negative tests: wrong_sha rejected {bads["wrong_sha"]["rejected"]} (`{bads["wrong_sha"]["out"]}`); bad_scalar {bads["bad_scalar"]["rejected"]}; bad_source {bads["bad_source"]["rejected"]}; bad_dup {bads["bad_dup"]["rejected"]}',
           f'- Immutability: S1 weight/config {weight_ok}, pack {pack_ok}, v0226 table {v226_ok}, v0229 cert data {v229_ok}; prereq v0231 {bool(v231_ok)}; old regression v0230/v0231 {reg_ok}',
           f'- Python-free: DLM verify {dlm_verify_pyfree}, wrapper {wrapper_pyfree}; no model weights in tree {no_weights}',
           '', '## Honest limits',
           '- The TSV carries metadata, scalar weights, and SHA-256 digests of source vectors/32-d latents; it does not carry float vectors or prove float32 semantics. Native Maru verifies table/format/count/uniqueness/positive scalar/source-model-config binding and table SHA; host built the digests from v0226 records.',
           '- DLM v0.0902 is a working copy with only the new bridge files; existing DLM core files are byte-identical to frozen v0.0901. The bridge is a native Maru queryable experience-table layer, not a new theorem prover or semantic ontology.',
           '- v0232 does not yet add S1 weight experience to the unified v0209 store/event log or measure downstream DLM task gains; those are v0233/v0234. Bad-table rejection covers wrong SHA, zero scalar, malformed source SHA, duplicate record id.',
           '- Pilot fixes disclosed: dry-run initially failed 20/21 because v0229 table_sha256 is SHA of v0226 records JSONL (26f1fe92…), not the derived 4-column TSV (0560b6d7…); prereq check corrected to records JSONL before final gate; native dynamic-size memory block used for full-table SHA-256; no thresholds changed.']
    (TREE/'docs/release-0232.md').write_text('\n'.join(lines)+'\n')
    root_rpt=R/'dlm_s1_weight_experience_0232_report.txt'; root_man=R/'dlm_s1_weight_experience_0232_manifest.json'
    root_rpt.write_bytes((TREE/'docs/release-0232.md').read_bytes()); root_man.write_bytes((OUT/'s1_weight_experience_bridge_0232_manifest.json').read_bytes())
    checks={
        'prereq_v0231_manifest_gate_verified': bool(v231_ok),
        'prereq_v0226_records_table_v0229_cert_verified': bool(records_ok and v226_ok and v229_ok),
        'table_built_216_provenance_hashes': bool(table_ok and len(host_by_id)==216),
        'dlm_v0902_core_identical_to_v0901': bool(core_ok),
        'dlm_v0902_only_new_bridge_files': bool(only_new),
        's1_weight_pack_immutable': bool(weight_ok and pack_ok),
        'dlm_verify_and_bridge_wrapper_python_free': bool(dlm_verify_pyfree and wrapper_pyfree),
        'native_verify_ok': bool(rc_main==0 and verify_ok),
        'native_load_and_status_ok': bool(load_ok and status_ok),
        'native_query_records_match_host': bool(main_ok and queries_match and len(q_outs)==len(query_ids)),
        'native_missing_query_ok': bool(missing_ok),
        'bad_wrong_table_sha_rejected': bool(bads['wrong_sha']['rejected']),
        'bad_zero_scalar_rejected': bool(bads['bad_scalar']['rejected']),
        'bad_malformed_source_sha_rejected': bool(bads['bad_source']['rejected']),
        'bad_duplicate_record_id_rejected': bool(bads['bad_dup']['rejected']),
        'bridge_logs_and_traces_hashed': bool(logs_hashed),
        'old_regression_v0230_v0231_pass': bool(reg_ok),
        'no_model_weights_in_tree': bool(no_weights),
        'static_no_handwritten_semantics': bool(static_ok),
        'manifest_and_root_hashes': True,
        'root_report_and_manifest_copied': True,
    }
    checks['manifest_and_root_hashes']=bool(manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}) and manifest['dataset_sha256']==sha(dp) and manifest['source_sha256']==sha(Path(__file__)) and root_man.read_bytes()==(OUT/'s1_weight_experience_bridge_0232_manifest.json').read_bytes())
    checks['root_report_and_manifest_copied']=bool(root_rpt.read_bytes()==(TREE/'docs/release-0232.md').read_bytes() and root_man.read_bytes()==(OUT/'s1_weight_experience_bridge_0232_manifest.json').read_bytes())
    audit={'version':'neurosym_v0.0232','gate':GATE,'suite':SUITE,'checks':checks,
           'observed':{'table_sha256':table_sha,'verify_out':verify_out,'query_ids':query_ids,'queries_match':queries_match,
                       'missing_ok':missing_ok,'bad_tests':{k:{kk:vv for kk,vv in bads[k].items() if kk!='trace_sha256'} for k in bads},
                       'dlm_core_preserved':core_ok,'extra_files':extra,'regression':reg,'manifest_sha256':manifest['manifest_sha256'],'elapsed_s':round(time.time()-t0,2)},
           'pass':all(checks.values())}
    (OUT/'s1_weight_experience_bridge_0232_audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True))
    print(json.dumps({'checks':checks,'observed':audit['observed'],'pass':audit['pass']},indent=2))
    print('NS232 checks',sum(1 for v in checks.values() if v),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print(GATE,'PASS' if audit['pass'] else 'FAIL')
    if audit['pass']: print(SUITE)

if __name__=='__main__': main()
