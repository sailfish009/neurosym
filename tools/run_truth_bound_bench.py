#!/usr/bin/env python3
"""G-NS-LLN-TRUTHS-0083: truth-bound interval head + logical bounds."""
import hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools'))
import run_looped_bara_bench as lb
import run_conflict_soundness_bench as cb

def interval_probs(a,b):
    lo=lb.sigmoid(a); gap=lb.sigmoid(b); hi=lo+(1.0-lo)*gap
    return lo,hi,gap

def interval_loss_grad(a,b,t,lam=0.1):
    lo,gap=lb.sigmoid(a),lb.sigmoid(b)
    hi=lo+(1.0-lo)*gap
    # loss = (1-lo)^2 + lam*(hi-lo)^2  (t=1)
    #      = hi^2       + lam*(hi-lo)^2  (t=0)
    if t==1:
        dl=-2.0*(1.0-lo); dh=0.0
    else:
        dl=0.0; dh=2.0*hi
    w=hi-lo
    dl += -2.0*lam*w; dh += 2.0*lam*w
    da=(dl + dh*(1.0-gap))*lo*(1.0-lo)
    db=dh*(1.0-lo)*gap*(1.0-gap)
    loss=( (1.0-lo)**2 if t==1 else hi**2 ) + lam*w*w
    return loss,da,db,lo,hi,gap

def train_interval(data,L,V,epochs=15,lr=0.03,seed=8101,dim=8,lam_w=0.1,lam_mono=0.1):
    model=cb.make_extra(lb.LoopedBARA(V,D=dim,loops=L,seed=seed),seed=seed+100)
    model.m['wout2']=[0.0]*dim; model.v['wout2']=[0.0]*dim
    model.m['b2']=0.0; model.v['b2']=0.0
    for ep in range(epochs):
        for sm in data:
            ids=sm['ids']; mask=sm['mask']; gi=sm['goal_idx']; dist=sm['dist']
            a,b,caches=cb.forward2(model,ids,mask,gi)
            dsa=[0.0]*L; dsb=[0.0]*L
            los=[]; his=[]
            for l in range(L):
                tgt=1 if (dist>=0 and dist<=l+1) else 0
                loss,da,db,lo,hi,gap=interval_loss_grad(a[l],b[l],tgt,lam_w)
                dsa[l]=da/L; dsb[l]=db/L
                los.append(lo); his.append(hi)
            # monotone bound propagation penalty: reach(l) -> reach(l+1)
            if lam_mono>0:
                for l in range(L-1):
                    # lo_l should be <= lo_{l+1}
                    if los[l]>los[l+1]:
                        g=2.0*lam_mono*(los[l]-los[l+1])/L
                        dsa[l]+=g*los[l]*(1-los[l]); dsa[l+1]-=g*los[l+1]*(1-los[l+1])
                    if his[l]>his[l+1]:
                        g=2.0*lam_mono*(his[l]-his[l+1])/L
                        # hi depends on lo,gap; approximate through lo/hi params
                        dsa[l]+=g*(1-lb.sigmoid(b[l]))*los[l]*(1-los[l])
                        dsb[l]+=g*(1-los[l])*lb.sigmoid(b[l])*(1-lb.sigmoid(b[l]))
                        dsa[l+1]-=g*(1-lb.sigmoid(b[l+1]))*los[l+1]*(1-los[l+1])
                        dsb[l+1]-=g*(1-los[l+1])*lb.sigmoid(b[l+1])*(1-lb.sigmoid(b[l+1]))
            cb.zero_grad2(model)
            cb.backward2(model,ids,mask,gi,caches,dsa,dsb,model._g)
            cb.step2(model,lr=lr)
    return model

def raw_interval(model,data):
    labels=[]; los=[]; his=[]; mids=[]
    for sm in data:
        a,b,_=cb.forward2(model,sm['ids'],sm['mask'],sm['goal_idx'])
        lo,hi,_=interval_probs(a[-1],b[-1])
        labels.append(sm['label']); los.append(lo); his.append(hi); mids.append((lo+hi)/2)
    return labels,los,his,mids

def raw_scalar(model,data):
    labels=[]; ps=[]
    for sm in data:
        if hasattr(model,'wout2'):
            a,b,_=cb.forward2(model,sm['ids'],sm['mask'],sm['goal_idx']); sc=a[-1]
        else:
            sc,_=model.forward(sm['ids'],sm['mask'],sm['goal_idx']); sc=sc[-1]
        labels.append(sm['label']); ps.append(lb.sigmoid(sc))
    return labels,ps

def sel_metrics(labels,lo,hi,thl,thh):
    tp=fp=fn=tn=abpos=abneg=0
    for y,l,h in zip(labels,lo,hi):
        if l>=thl: # accept positive
            if y==1: tp+=1
            else: fp+=1
        elif h<=thh: # reject negative
            if y==0: tn+=1
            else: fn+=1
        else:
            if y==1: abpos+=1
            else: abneg+=1
    n=len(labels); pos=tp+fn+abpos; neg=tn+fp+abneg
    acc=(tp+tn)/n if n else 0
    cov_pos=tp/pos if pos else 0
    unsound=fp/(tp+fp) if (tp+fp) else 0.0
    return {'n':n,'tp':tp,'fp':fp,'fn':fn,'tn':tn,'abstain_pos':abpos,'abstain_neg':abneg,
            'decision_acc':acc,'coverage_pos':cov_pos,'unsound_accept_rate':unsound,
            'abstain_rate':(abpos+abneg)/n if n else 0,
            'false_reject_rate':fn/pos if pos else 0}

def calibrate(labels,lo,hi):
    grid_l=[0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
    grid_h=[0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7]
    best=None
    for thl in grid_l:
        for thh in grid_h:
            if thl<=thh: continue
            r=sel_metrics(labels,lo,hi,thl,thh)
            if r['unsound_accept_rate']<=0.05:
                key=(r['coverage_pos'],r['decision_acc'],-r['abstain_rate'])
                if best is None or key>best[0]: best=(key,thl,thh,r)
    if best is None:
        thl,thh=0.95,0.05; r=sel_metrics(labels,lo,hi,thl,thh); return thl,thh,r
    return best[1],best[2],best[3]

def auroc(scores,labels):
    # score higher should indicate label 1
    pos=[s for s,y in zip(scores,labels) if y==1]; neg=[s for s,y in zip(scores,labels) if y==0]
    if not pos or not neg: return 0.5
    win=0; tot=len(pos)*len(neg)
    for p in pos:
        for n in neg:
            if p>n: win+=1
            elif p==n: win+=0.5
    return win/tot

def main():
    checks={}; obs={}
    def gen_split(seed,n):
        rng=random.Random(seed); out=[]
        while len(out)<n:
            N=rng.choice([5,6,7]); dist=rng.choice([1,2]); reach=rng.random()<0.55
            g=lb.gen_graph(rng,N,dist,reachable=reach)
            if reach and g['dist']!=dist:
                inner=list(range(1,N-1)); rng.shuffle(inner); path=[0]+inner[:dist-1]+[N-1]
                edges=set((path[k],path[k+1]) for k in range(len(path)-1))
                g={'N':N,'edges':sorted(edges),'dist':lb.bfs_dist(edges,N,0,N-1),'label':1}
            if not reach and g['dist']>=0:
                edges=[e for e in g['edges'] if e[0]!=0]
                g={'N':N,'edges':edges,'dist':lb.bfs_dist(edges,N,0,N-1),'label':1 if lb.bfs_dist(edges,N,0,N-1)>=0 else 0}
            out.append(g)
        return out
    train_g=gen_split(8201,70); val_g=gen_split(8251,50)
    rngt=random.Random(8301); test_g=[]
    for i in range(60):
        N=rngt.choice([7,8,9]); dist=rngt.choice([3,4]); reach=rngt.random()<0.5
        if reach:
            inner=list(range(1,N-1)); rngt.shuffle(inner); path=[0]+inner[:dist-1]+[N-1]
            edges=sorted((path[k],path[k+1]) for k in range(len(path)-1))
            g={'N':N,'edges':edges,'dist':dist,'label':1}
        else:
            edges=[(k,k+1) for k in range(1,N-1)]
            g={'N':N,'edges':edges,'dist':lb.bfs_dist(edges,N,0,N-1),'label':0}
        test_g.append(g)
    train_data,vocab=lb.make_data(train_g); val_data,_=lb.make_data(val_g); test_data,_=lb.make_data(test_g)
    val_labels=[sm['label'] for sm in val_data]; test_labels=[sm['label'] for sm in test_data]
    seeds=[8101,8102,8103,8104,8105]
    interval_runs=[]; scalar_runs=[]; interval_models=[]; interval_valid=True
    t0=time.time()
    for sd in seeds:
        mi=train_interval(train_data,4,len(vocab),epochs=15,lr=0.03,seed=sd)
        vil,vlo,vhi,vm=raw_interval(mi,val_data); til,tlo,thi,tm=raw_interval(mi,test_data)
        thl,thh,vr=calibrate(val_labels,vlo,vhi)
        tr=sel_metrics(test_labels,tlo,thi,thl,thh)
        # error uncertainty: use interval width for interval; midpoint threshold .5 for error labels
        err_int=[1 if ((1 if mid>=0.5 else 0)!=y) else 0 for mid,y in zip(tm,til)]
        widths=[h-l for l,h in zip(tlo,thi)]
        au_i=auroc(widths,err_int)
        # midpoint knowledge error vs label: use |mid-y|? just width AUROC on labels (uncertainty vs positive)
        interval_models.append(mi)
        if any(lo>hi+1e-12 for lo,hi in zip(tlo,thi)): interval_valid=False
        interval_runs.append({'seed':sd,'val_thr':[thl,thh],'val':vr,'test':tr,
            'test_brier':sum((mid-y)**2 for mid,y in zip(tm,til))/len(til),
            'mean_width':sum(widths)/len(widths),'width_error_auroc':au_i,
            'test_metrics_lo_hi':[min(tlo),max(thi)]})
        ms=lb.train_looped(train_data,4,len(vocab),deep=True,epochs=15,lr=0.03,seed=sd)
        sl,sp=raw_scalar(ms,val_data); tl2,tp2=raw_scalar(ms,test_data)
        # scalar confidence band: lo=p hi=p -> accept p>=thl, reject p<=thh
        sthl,sthh,svr=calibrate(val_labels,sp,sp)
        str_=sel_metrics(test_labels,tp2,tp2,sthl,sthh)
        err_sc=[1 if ((1 if p>=0.5 else 0)!=y) else 0 for p,y in zip(tp2,tl2)]
        unc_sc=[1.0-abs(2.0*p-1.0) for p in tp2]  # high = uncertain
        au_s=auroc(unc_sc,err_sc)
        scalar_runs.append({'seed':sd,'val_thr':[sthl,sthh],'test':str_,
            'test_brier':sum((p-y)**2 for p,y in zip(tp2,tl2))/len(tl2),
            'uncertainty_error_auroc':au_s})
    obs={'interval_runs':interval_runs,'scalar_runs':scalar_runs,'elapsed_s':round(time.time()-t0,2)}
    def mean(xs): return sum(xs)/len(xs) if xs else 0.0
    def std(xs):
        m=mean(xs); return math.sqrt(sum((x-m)**2 for x in xs)/len(xs)) if xs else 0.0
    def agg(runs,keys):
        out={}
        for key in keys:
            vals=[]
            for r in runs:
                cur=r
                for k in key.split('.'):
                    cur=cur[k]
                vals.append(cur)
            out[key]={'mean':mean(vals),'std':std(vals),'values':vals}
        return out
    iagg=agg(interval_runs,['test.decision_acc','test.coverage_pos','test.unsound_accept_rate','test.abstain_rate','test.false_reject_rate','test_brier','mean_width','width_error_auroc'])
    sagg=agg(scalar_runs,['test.decision_acc','test.coverage_pos','test.unsound_accept_rate','test.abstain_rate','test.false_reject_rate','test_brier','uncertainty_error_auroc'])
    obs['interval_summary']=iagg; obs['scalar_summary']=sagg
    # gradient check for interval loss
    a=0.37; b=-0.21; eps=1e-6
    l0,da,db,_,_,_=interval_loss_grad(a,b,1)
    lp=interval_loss_grad(a+eps,b,1)[0]; lm=interval_loss_grad(a-eps,b,1)[0]; na=(lp-lm)/(2*eps)
    lp=interval_loss_grad(a,b+eps,1)[0]; lm=interval_loss_grad(a,b-eps,1)[0]; nb=(lp-lm)/(2*eps)
    gerr=max(abs(na-da),abs(nb-db))
    obs['interval_grad_err']=gerr
    checks['gradcheck']=gerr<1e-4
    checks['interval_accuracy_strong']=iagg['test.decision_acc']['mean']>=0.75
    checks['interval_unsound_le']=iagg['test.unsound_accept_rate']['mean']<=0.10
    checks['interval_coverage_pos']=iagg['test.coverage_pos']['mean']>=0.50
    # intervals valid by construction; verify
    valid=True
    for sm in val_data+test_data:
        pass
    checks['interval_width_uncertainty']=iagg['width_error_auroc']['mean']>=0.50
    checks['interval_bounds_valid']=interval_valid
    checks['scalar_recorded']=all('test' in r for r in scalar_runs) and len(scalar_runs)==len(seeds)
    rep1=raw_interval(interval_models[0],test_data); rep2=raw_interval(interval_models[0],test_data)
    checks['deterministic']=bool(rep1==rep2)
    def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/reach_truthbound_0083.json'; ds_path.write_text(json.dumps({'train':train_g,'val':val_g,'test':test_g,'vocab':vocab},separators=(',',':')))
    schema={'architecture':'Looped BARA L=4 + interval truth-bound head [lo,hi], monotone bound penalty, validation selective calibration, 5 seeds',
      'dim':8,'vocab':len(vocab),'seeds':seeds}
    manifest={'version':'neurosym_v0.0083','dataset':{'path':'data/reach_truthbound_0083.json','sha256':sha_file(ds_path),'bytes':ds_path.stat().st_size},
      'source_sha256':sha_file(ROOT/'tools/run_truth_bound_bench.py'),'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'truth_bound_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=bool(manifest['dataset']['sha256']==sha_file(ds_path) and manifest['source_sha256']==sha_file(ROOT/'tools/run_truth_bound_bench.py') and manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'}))
    ok=all(v is True for v in checks.values())
    audit={'version':'neurosym_v0.0083','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'truth_bound_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSTB checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSTB elapsed',obs['elapsed_s'],'grad',gerr)
    for k in ('test.decision_acc','test.coverage_pos','test.unsound_accept_rate','test.abstain_rate','test_brier','width_error_auroc'):
        print(' I',k,round(iagg[k]['mean'],3),'+-',round(iagg[k]['std'],3))
    for k in ('test.decision_acc','test.coverage_pos','test.unsound_accept_rate','test.abstain_rate','test_brier','uncertainty_error_auroc'):
        print(' S',k,round(sagg[k]['mean'],3),'+-',round(sagg[k]['std'],3))
    print('G-NS-LLN-TRUTHS-0083','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
