#!/usr/bin/env python3
"""Parallel first-batch variant sweep for neurosym_v0.0007 (Copy len3 train, L3/L4 eval)."""
import argparse, concurrent.futures, json, os, re, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MARU_ROOT = Path(os.environ.get("MARU_ROOT", "/research/maru_v0.0005")).resolve()
BIN = str(Path(os.environ.get("MARU_RUNTIME", str(MARU_ROOT / "runtime/maru-socket"))))
CH = [str(MARU_ROOT / p.strip()) for p in (MARU_ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / p.strip()) for p in (ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / "tests/support.l")]

VARIANTS = [
    ("baseline", {}, 0, "adam"),
    ("att_top1", {"*tf-att-topk*": 1}, 0, "adam"),
    ("att_top2", {"*tf-att-topk*": 2}, 0, "adam"),
    ("pos_none", {"*tf-pos-mode*": 1}, 0, "adam"),
    ("pos_rel", {"*tf-pos-mode*": 2}, 0, "adam"),
    ("ffn_width0", {"*tf-ffn-mode*": 1}, 0, "adam"),
    ("bias_on", {"*tf-use-bias*": 1}, 0, "adam"),
    ("sign_step", {}, 0, "sign"),
    ("loop_t2", {}, 2, "adam"),
    ("loop_t3", {}, 3, "adam"),
]

def make_script(name, flags, loop_t, opt, steps, lr):
    lines = ["(tf-reset-flags)"]
    for k, v in flags.items():
        lines.append(f"(set {k} {v})")
    model_expr = (f"(tf-random-model-looped CR-V 8 2 4 16 16 {loop_t} 12345)"
                  if loop_t > 1 else "(tf-random-model CR-V 8 2 4 16 16 1 12345)")
    lines += [
        f"(define V-M {model_expr})",
        "(define V-MV (if (> (tf-llength (tf-nth V-M 9)) 1) (tf-singleton-model V-M) V-M))",
        "(define V-ST (tf-adam-init V-MV))",
        "(define V-MASK (cr-mask 3))",
        "(define V-S 0) (define V-LOG ()) (define V-RUN 0)",
        f"(while (< V-S {steps})",
        "  (let* ((idx (cr-train-id V-S 3))",
        "         (d (cr-digits idx 3))",
        "         (inp (cr-tokens d false))",
        "         (tgt (cr-targets d false))",
        "         (b (tf-backward-masked V-M inp tgt V-MASK))",
        "         (loss (tf-nth b 0)))",
    ]
    # Always compute tied-layer gview before choosing optimizer (fixes loop+sign leak).
    lines += [
        "    (if (> (tf-llength (tf-nth V-M 9)) 1)",
        "        (let* ((summed (tf-sum-grad-layers (tf-nth b 3) 8 16))",
        "               (gview (list (tf-nth b 0) (tf-nth b 1) (tf-nth b 2) (list summed)",
        "                            (tf-nth b 4) (tf-nth b 5) (tf-nth b 6))))",
    ]
    if opt == "sign":
        lines.append(f"          (tf-sign-step! V-MV gview {lr} 0))")
    else:
        lines.append(f"          (set V-ST (tf-adam-step! V-MV gview V-ST {lr})))")
    if opt != "sign":
        lines.append(f"        (set V-ST (tf-adam-step! V-M b V-ST {lr})))")
    else:
        lines.append(f"        (tf-sign-step! V-MV b {lr} 0))")
    lines.append("")
    lines = [l for l in lines if l != ""]
    lines += [
        "    (set V-RUN (+ V-RUN loss))",
        "    (if (= (- (+ V-S 1) (* (/ (+ V-S 1) 1000) 1000)) 0)",
        "        (begin (set V-LOG (tf-append1 V-LOG (list (+ V-S 1) (tf-qdiv V-RUN (* 1000 TF-ONE))))) (set V-RUN 0)))",
        "    (set V-S (+ V-S 1))))",
        f'(emit "VAR-NAME" "{name}")',
        '(emit "VAR-LOG" V-LOG)',
        '(emit "VAR-L3" (list (cr-eval V-M 3 false) (cr-loss-eval V-M 3 false)))',
        '(emit "VAR-L4" (list (cr-eval V-M 4 false) (cr-loss-eval V-M 4 false)))',
    ]
    return "\n".join(lines) + "\n"

def run_one(cfg, steps, lr, outdir):
    name, flags, loop_t, opt = cfg
    script = make_script(name, flags, loop_t, opt, steps, lr)
    sp = outdir / f"{name}.l"
    sp.write_text(script)
    t0 = time.perf_counter()
    p = subprocess.run([BIN] + CH + [str(sp)], cwd=ROOT, capture_output=True, text=True, timeout=900)
    dt = time.perf_counter() - t0
    (outdir / f"{name}.txt").write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        return {"name": name, "error": p.stdout[-500:] + p.stderr[-500:], "wall_s": dt}
    txt = p.stdout
    def grab(tag):
        m = re.search(r"@@" + re.escape(tag) + r" (.*)@@", txt)
        return m.group(1) if m else None
    return {"name": name, "flags": flags, "loop_t": loop_t, "opt": opt,
            "log": grab("VAR-LOG"), "L3": grab("VAR-L3"), "L4": grab("VAR-L4"),
            "wall_s": round(dt, 2), "raw": txt}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=int, default=655)
    ap.add_argument("--only", default="")
    ap.add_argument("--doc", default="")
    args = ap.parse_args()
    outdir = ROOT / "out/variants"; outdir.mkdir(parents=True, exist_ok=True)
    cfg = [c for c in VARIANTS if (not args.only or c[0] in args.only.split(","))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cfg)) as ex:
        futs = [ex.submit(run_one, c, args.steps, args.lr, outdir) for c in cfg]
        results = [f.result() for f in futs]
    with open(ROOT / "out/variant_registry.jsonl", "a") as f:
        for r in results:
            rr = {k: v for k, v in r.items() if k != "raw"}
            f.write(json.dumps(rr) + "\n")
    print("VARIANT-BATCH results steps=%d lr=%d" % (args.steps, args.lr))
    for r in results:
        if "error" in r:
            print("ERR", r["name"], r["error"].replace("\n", " | ")[:200])
        else:
            print("VAR", r["name"], "L3", r["L3"], "L4", r["L4"], "wall_s", r["wall_s"])
    if args.doc:
        lines = ["# neurosym_v0.0007 variant batch (%d steps, lr=%d Q16)" %
                 (args.steps, args.lr), "",
                 "| variant | flags | loop T | opt | L3 eval (exact/total, token, loss) | L4 OOD eval | wall s |",
                 "|---|---|---|---|---|---|---|"]
        for r in results:
            if "error" in r:
                lines.append("| %s | ERROR | - | - | %s | - | %.1f |" %
                             (r["name"], r["error"].replace("\n", " ")[:120], r["wall_s"]))
            else:
                lines.append("| %s | %s | %d | %s | `%s` | `%s` | %.1f |" %
                             (r["name"], r["flags"] or "{}", r["loop_t"], r["opt"],
                              r["L3"], r["L4"], r["wall_s"]))
        Path(ROOT / args.doc).write_text("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
