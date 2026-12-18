#!/usr/bin/env python3
"""Second-batch variant sweep: convergence isolation + STE/sparse/sign-EMA."""
import argparse, concurrent.futures, json, os, re, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MARU_ROOT = Path(os.environ.get("MARU_ROOT", "/research/maru_v0.0005")).resolve()
BIN = str(Path(os.environ.get("MARU_RUNTIME", str(MARU_ROOT / "runtime/maru-socket"))))
CH = [str(MARU_ROOT / p.strip()) for p in (MARU_ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / p.strip()) for p in (ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / "tests/support.l")]

# name, flags, loop_t, opt, schedule [(until_step, lr), ...]
B2 = [
 ("baseline_decay", {}, 0, "adam", [(1000,655),(2000,328),(3000,164)]),
 ("loop_t2_decay", {}, 2, "adam", [(1000,655),(2000,328),(3000,164)]),
 ("loop_t3_decay", {}, 3, "adam", [(1000,655),(2000,328),(3000,164)]),
 ("bias_on_decay", {"*tf-use-bias*":1}, 0, "adam", [(1000,655),(2000,328),(3000,164)]),
 ("att_top2_decay", {"*tf-att-topk*":2}, 0, "adam", [(1000,655),(2000,328),(3000,164)]),
 ("loop_t2_eps4096", {"*tf-adam-eps*":4096}, 2, "adam", [(3000,655)]),
 ("att_ste_top1", {"*tf-att-ste*":1}, 0, "adam", [(3000,655)]),
 ("ffn_top2", {"*tf-ffn-mode*":2}, 0, "adam", [(3000,655)]),
 ("sign_ema", {}, 0, "sign_ema", [(3000,128)]),
]

def lr_expr(schedule):
    # nested if on V-S
    expr = str(schedule[-1][1])
    for upto, lr in reversed(schedule[:-1]):
        expr = f"(if (< V-S {upto}) {lr} {expr})"
    return expr

def make_script(cfg, steps, th):
    name, flags, loop_t, opt, schedule = cfg
    lines = ["(tf-reset-flags)"]
    for k,v in flags.items(): lines.append(f"(set {k} {v})")
    model = (f"(tf-random-model-looped CR-V 8 2 4 16 16 {loop_t} 12345)"
             if loop_t>1 else "(tf-random-model CR-V 8 2 4 16 16 1 12345)")
    lines += [
      f"(define V-M {model})",
      "(define V-MV (if (> (tf-llength (tf-nth V-M 9)) 1) (tf-singleton-model V-M) V-M))",
      "(define V-ST (tf-adam-init V-MV))",
      "(define V-MASK (cr-mask 3))",
      "(define V-S 0) (define V-LOG ()) (define V-CURVE ()) (define V-RUN 0)",
      f"(while (< V-S {steps})",
      f"  (let* ((lr {lr_expr(schedule)})",
      "         (idx (cr-train-id V-S 3))",
      "         (d (cr-digits idx 3))",
      "         (inp (cr-tokens d false))",
      "         (tgt (cr-targets d false))",
      "         (b (tf-backward-masked V-M inp tgt V-MASK))",
      "         (loss (tf-nth b 0))",
      "         (g (if (> (tf-llength (tf-nth V-M 9)) 1)",
      "                (let* ((summed (tf-sum-grad-layers (tf-nth b 3) 8 16)))",
      "                  (list (tf-nth b 0) (tf-nth b 1) (tf-nth b 2) (list summed)",
      "                        (tf-nth b 4) (tf-nth b 5) (tf-nth b 6)))",
      "                b)))",
    ]
    if opt == "sign_ema":
        lines.append(f"    (tf-sign-ema-step! V-MV g V-ST lr {th})")
    else:
        lines.append("    (set V-ST (tf-adam-step! V-MV g V-ST lr))")
    lines += [
      "    (set V-RUN (+ V-RUN loss))",
      "    (if (= (- (+ V-S 1) (* (/ (+ V-S 1) 500) 500)) 0)",
      "        (begin",
      "          (set V-LOG (tf-append1 V-LOG (list (+ V-S 1) (tf-qdiv V-RUN (* 500 TF-ONE)))))",
      "          (set V-RUN 0)",
      "          (set V-CURVE (tf-append1 V-CURVE",
      "             (list (+ V-S 1) (cr-eval V-M 3 false) (cr-loss-eval V-M 3 false))))))",
      "    (set V-S (+ V-S 1))))",
      f'(emit "VAR-NAME" "{name}")',
      '(emit "VAR-LOG" V-LOG)',
      '(emit "VAR-CURVE" V-CURVE)',
      '(emit "VAR-L3" (list (cr-eval V-M 3 false) (cr-loss-eval V-M 3 false)))',
      '(emit "VAR-L4" (list (cr-eval V-M 4 false) (cr-loss-eval V-M 4 false)))',
    ]
    return "\n".join(lines)+"\n"

def run_one(cfg, steps, th, outdir):
    name = cfg[0]
    script = make_script(cfg, steps, th)
    sp = outdir / f"{name}.l"; sp.write_text(script)
    t0 = time.perf_counter()
    p = subprocess.run([BIN]+CH+[str(sp)], cwd=ROOT, capture_output=True, text=True, timeout=900)
    dt = time.perf_counter()-t0
    (outdir / f"{name}.txt").write_text(p.stdout+p.stderr)
    if p.returncode != 0:
        return {"name": name, "error": (p.stdout+p.stderr)[-700:], "wall_s": round(dt,2)}
    def grab(tag):
        m = re.search(r"@@"+re.escape(tag)+r" (.*)@@", p.stdout)
        return m.group(1) if m else None
    return {"name": name, "flags": cfg[1], "loop_t": cfg[2], "opt": cfg[3],
            "schedule": cfg[4], "log": grab("VAR-LOG"), "curve": grab("VAR-CURVE"),
            "L3": grab("VAR-L3"), "L4": grab("VAR-L4"), "wall_s": round(dt,2)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--th", type=int, default=64)
    ap.add_argument("--only", default="")
    ap.add_argument("--doc", default="")
    args = ap.parse_args()
    outdir = ROOT / "out/variants2"; outdir.mkdir(parents=True, exist_ok=True)
    cfg = [c for c in B2 if (not args.only or c[0] in args.only.split(","))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cfg)) as ex:
        results = [f.result() for f in [ex.submit(run_one,c,args.steps,args.th,outdir) for c in cfg]]
    with open(ROOT / "out/variant_registry.jsonl", "a") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("VARIANT-BATCH2 results steps=%d th=%d" % (args.steps, args.th))
    for r in results:
        if "error" in r:
            print("ERR", r["name"], r["error"].replace("\n"," ")[:200])
        else:
            print("VAR", r["name"], "L3", r["L3"], "L4", r["L4"], "wall_s", r["wall_s"])
    if args.doc:
        lines = ["# neurosym_v0.0007 variant batch 2 (3000 steps)", "",
                 "| variant | flags | loop T | opt | schedule | L3 final | L4 final | wall s |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in results:
            if "error" in r:
                lines.append("| %s | ERROR | - | - | - | %s | - | %.1f |" %
                             (r["name"], r["error"].replace("\n"," ")[:120], r["wall_s"]))
            else:
                lines.append("| %s | %s | %d | %s | %s | `%s` | `%s` | %.1f |" %
                             (r["name"], r["flags"] or "{}", r["loop_t"], r["opt"],
                              r["schedule"], r["L3"], r["L4"], r["wall_s"]))
        lines += ["", "## Periodic curves (every 500 steps: step, L3 eval, L3 loss)", ""]
        for r in results:
            if "error" not in r:
                lines.append(f"- **{r['name']}**: `{r['curve']}`")
                lines.append(f"  - train-500 averages: `{r['log']}`")
        Path(ROOT / args.doc).write_text("\n".join(lines)+"\n")

if __name__ == "__main__":
    main()
