#!/usr/bin/env python3
"""Batch 3: leading decayed variants x Copy/Reverse x seeds (2000 steps)."""
import argparse, concurrent.futures, json, os, re, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MARU_ROOT = Path(os.environ.get("MARU_ROOT", "/research/maru_v0.0005")).resolve()
BIN = str(Path(os.environ.get("MARU_RUNTIME", str(MARU_ROOT / "runtime/maru-socket"))))
CH = [str(MARU_ROOT / p.strip()) for p in (MARU_ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / p.strip()) for p in (ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / "tests/support.l")]

ADAM_SCHED = [(700,655),(1400,328),(2000,164)]
SIGN_SCHED = [(700,128),(1400,64),(2000,32)]
VARIANTS = [
 ("baseline_decay", {}, 0, "adam", ADAM_SCHED),
 ("loop_t2_decay", {}, 2, "adam", ADAM_SCHED),
 ("att_ste_decay", {"*tf-att-ste*":1}, 0, "adam", ADAM_SCHED),
 ("ffn_top2_decay", {"*tf-ffn-mode*":2}, 0, "adam", ADAM_SCHED),
 ("sign_ema_decay", {}, 0, "sign_ema", SIGN_SCHED),
]
SEEDS = [12345, 777]
TASKS = ["copy", "reverse"]

def lr_expr(sched):
    e = str(sched[-1][1])
    for upto, lr in reversed(sched[:-1]):
        e = f"(if (< V-S {upto}) {lr} {e})"
    return e

def script(name, flags, loop_t, opt, sched, task, seed, steps):
    rev = "true" if task == "reverse" else "false"
    lines = ["(tf-reset-flags)"]
    for k,v in flags.items(): lines.append(f"(set {k} {v})")
    model = (f"(tf-random-model-looped CR-V 8 2 4 16 16 {loop_t} {seed})"
             if loop_t>1 else f"(tf-random-model CR-V 8 2 4 16 16 1 {seed})")
    lines += [
      f"(define V-M {model})",
      "(define V-MV (if (> (tf-llength (tf-nth V-M 9)) 1) (tf-singleton-model V-M) V-M))",
      "(define V-ST (tf-adam-init V-MV))",
      "(define V-MASK (cr-mask 3))",
      f"(define V-REV {rev})",
      "(define V-S 0) (define V-LOG ()) (define V-CURVE ()) (define V-RUN 0)",
      f"(while (< V-S {steps})",
      f"  (let* ((lr {lr_expr(sched)})",
      "         (idx (cr-train-id V-S 3))",
      "         (d (cr-digits idx 3))",
      "         (inp (cr-tokens d V-REV))",
      "         (tgt (cr-targets d V-REV))",
      "         (b (tf-backward-masked V-M inp tgt V-MASK))",
      "         (loss (tf-nth b 0))",
      "         (g (if (> (tf-llength (tf-nth V-M 9)) 1)",
      "                (let* ((summed (tf-sum-grad-layers (tf-nth b 3) 8 16)))",
      "                  (list (tf-nth b 0) (tf-nth b 1) (tf-nth b 2) (list summed)",
      "                        (tf-nth b 4) (tf-nth b 5) (tf-nth b 6)))",
      "                b)))",
    ]
    if opt == "sign_ema":
        lines.append("    (tf-sign-ema-step! V-MV g V-ST lr 64)")
    else:
        lines.append("    (set V-ST (tf-adam-step! V-MV g V-ST lr))")
    lines += [
      "    (set V-RUN (+ V-RUN loss))",
      "    (if (= (- (+ V-S 1) (* (/ (+ V-S 1) 500) 500)) 0)",
      "        (begin",
      "          (set V-LOG (tf-append1 V-LOG (list (+ V-S 1) (tf-qdiv V-RUN (* 500 TF-ONE)))))",
      "          (set V-RUN 0)",
      "          (set V-CURVE (tf-append1 V-CURVE",
      "             (list (+ V-S 1) (cr-eval V-M 3 V-REV) (cr-loss-eval V-M 3 V-REV))))))",
      "    (set V-S (+ V-S 1))))",
      f'(emit "VAR-NAME" "{name}")',
      '(emit "VAR-L3" (list (cr-eval V-M 3 V-REV) (cr-loss-eval V-M 3 V-REV)))',
      '(emit "VAR-L4" (list (cr-eval V-M 4 V-REV) (cr-loss-eval V-M 4 V-REV)))',
    ]
    return "\n".join(lines)+"\n"

def run_one(job, steps, outdir):
    name, flags, loop_t, opt, sched, task, seed = job
    tag = f"{name}__{task}__s{seed}"
    sp = outdir / f"{tag}.l"; sp.write_text(script(name,flags,loop_t,opt,sched,task,seed,steps))
    t0 = time.perf_counter()
    p = subprocess.run([BIN]+CH+[str(sp)], cwd=ROOT, capture_output=True, text=True, timeout=900)
    dt = time.perf_counter()-t0
    (outdir / f"{tag}.txt").write_text(p.stdout+p.stderr)
    if p.returncode != 0:
        return {"variant":name,"task":task,"seed":seed,"error":(p.stdout+p.stderr)[-500:],"wall_s":round(dt,2)}
    def grab(t):
        m = re.search(r"@@"+re.escape(t)+r" (.*)@@", p.stdout)
        return m.group(1) if m else None
    return {"variant":name,"flags":flags,"loop_t":loop_t,"opt":opt,"task":task,"seed":seed,
            "L3":grab("VAR-L3"),"L4":grab("VAR-L4"),"wall_s":round(dt,2)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", default="12345,777")
    ap.add_argument("--tasks", default="copy,reverse")
    ap.add_argument("--doc", default="")
    args = ap.parse_args()
    seeds=[int(x) for x in args.seeds.split(',')]
    tasks=args.tasks.split(',')
    jobs=[(n,f,t,o,sc,tk,s) for (n,f,t,o,sc) in VARIANTS for tk in tasks for s in seeds]
    outdir=ROOT/"out/batch3"; outdir.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        results=[f.result() for f in [ex.submit(run_one,j,args.steps,outdir) for j in jobs]]
    with open(ROOT/"out/variant_registry.jsonl","a") as f:
        for r in results: f.write(json.dumps(r)+"\n")
    print("BATCH3 results steps=%d seeds=%s tasks=%s" % (args.steps,seeds,tasks))
    for r in results:
        if "error" in r: print("ERR", r["variant"],r["task"],r["seed"],r["error"].replace("\n"," ")[:140])
        else: print("B3", r["variant"],r["task"],r["seed"],"L3",r["L3"],"L4",r["L4"])
    if args.doc:
        lines=["# neurosym_v0.0007 Batch 3 (leading variants x Copy/Reverse x seeds, %d steps)"%args.steps,"",
               "| variant | task | seed | L3 | L4 | wall s |","|---|---|---|---|---|---|"]
        for r in results:
            if "error" in r:
                lines.append("| %s | %s | %d | ERROR %s | - | %.1f |"%(r["variant"],r["task"],r["seed"],r["error"].replace("\n"," ")[:80],r["wall_s"]))
            else:
                lines.append("| %s | %s | %d | `%s` | `%s` | %.1f |"%(r["variant"],r["task"],r["seed"],r["L3"],r["L4"],r["wall_s"]))
        Path(ROOT/args.doc).write_text("\n".join(lines)+"\n")

if __name__=="__main__": main()
