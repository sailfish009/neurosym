#!/usr/bin/env python3
"""Neurosymbolic probe 1: train small Copy model, extract discrete attention pointers,
apply symbolic pointer-copy executor, compare neural logits vs symbolic output on L3/L4."""
import argparse, json, os, re, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MARU_ROOT = Path(os.environ.get("MARU_ROOT", "/research/maru_v0.0005")).resolve()
BIN = str(Path(os.environ.get("MARU_RUNTIME", str(MARU_ROOT / "runtime/maru-socket"))))
CH = [str(MARU_ROOT / p.strip()) for p in (MARU_ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / p.strip()) for p in (ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / "tests/support.l")]

def script(variant, steps, seed):
    flags = []
    if variant == "ste": flags = ["(set *tf-att-ste* 1)"]
    elif variant == "content": flags = ["(set *tf-pos-mode* 1)", "(set *tf-att-score-mode* 1)"]
    elif variant == "rel": flags = ["(set *tf-pos-mode* 1)", "(set *tf-att-rel-learn* 1)"]
    lines = ["(tf-reset-flags)"] + flags
    if variant == "rel": lines.append("(tf-relbias-init 2 16)")
    lines += [
      f"(define M (tf-random-model CR-V 8 2 4 16 16 1 {seed}))",
      "(define ST (tf-adam-init M))",
      "(define MASK (cr-mask 3))",
      "(define S 0)",
      "(define-function lr-at (s) (if (< s 700) 655 (if (< s 1400) 328 164)))",
      f"(while (< S {steps})",
      "  (let* ((idx (cr-train-id S 3)) (d (cr-digits idx 3)))",
    ]
    if variant == "rel": lines.append("    (tf-relbias-zero-grad)")
    lines += [
      "    (let ((b (tf-backward-masked M (cr-tokens d false) (cr-targets d false) MASK)))",
      "      (set ST (tf-adam-step! M b ST (lr-at S)))",
    ]
    if variant == "rel": lines.append("      (tf-relbias-sgd! 256)")
    lines += [
      "      )",
      "    (set S (+ S 1))))",
      '(emit "NS-L3" (list (cr-eval M 3 false) (cr-loss-eval M 3 false)))',
      '(emit "NS-L4" (list (cr-eval M 4 false) (cr-loss-eval M 4 false)))',
      '(emit "NS-PTR-L3-COPY" (ns-eval-all-heads M 2 3 false))',
      '(emit "NS-PTR-L4-COPY" (ns-eval-all-heads M 2 4 false))',
      '(emit "NS-PTR-L3-REV" (ns-eval-all-heads M 2 3 true))',
      '(emit "NS-OFF-L3" (ns-eval-offset-all M 3 0))',
      '(emit "NS-OFF-L4" (ns-eval-offset-all M 4 0))',
    ]
    return "\n".join(lines) + "\n"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--steps",type=int,default=2000); ap.add_argument("--seed",type=int,default=12345)
    ap.add_argument("--variants",default="base,ste,content,rel"); ap.add_argument("--doc",default="")
    args=ap.parse_args()
    outdir=ROOT/"out/neurosym"; outdir.mkdir(parents=True,exist_ok=True)
    results=[]
    for variant in args.variants.split(','):
        sp=outdir/f"{variant}.l"; sp.write_text(script(variant,args.steps,args.seed))
        t0=time.perf_counter()
        p=subprocess.run([BIN]+CH+[str(sp)],cwd=ROOT,capture_output=True,text=True,timeout=600)
        dt=time.perf_counter()-t0
        (outdir/f"{variant}.txt").write_text(p.stdout+p.stderr)
        if p.returncode!=0:
            results.append({"variant":variant,"error":(p.stdout+p.stderr)[-500:],"wall_s":round(dt,2)}); continue
        def grab(t):
            m=re.search(r"@@"+re.escape(t)+r" (.*)@@",p.stdout); return m.group(1) if m else None
        results.append({"variant":variant,"L3":grab("NS-L3"),"L4":grab("NS-L4"),
            "ptr_l3_copy":grab("NS-PTR-L3-COPY"),"ptr_l4_copy":grab("NS-PTR-L4-COPY"),
            "ptr_l3_rev":grab("NS-PTR-L3-REV"),
            "off_l3":grab("NS-OFF-L3"),"off_l4":grab("NS-OFF-L4"),"wall_s":round(dt,2)})
    print("NEUROSYM results steps=%d seed=%d"%(args.steps,args.seed))
    for r in results:
        print(r)
    if args.doc:
        lines=["# neurosym_v0.0007 neurosymbolic probe 1 (%d steps, seed %d)"%(args.steps,args.seed),"",
               "Neural attention pointer -> symbolic executor: output token = input[argmax attention key].","",
               "| variant | neural L3 | neural L4 | L3 copy pointer heads (exactBody ptrTok toks) | L4 copy pointer | L3 reverse pointer | wall s |",
               "|---|---|---|---|---|---|---|"]
        for r in results:
            if "error" in r: lines.append(f"| {r['variant']} | ERROR | {r['error'][:100]} | - | - | - | {r['wall_s']} |")
            else: lines.append(f"| {r['variant']} | `{r['L3']}` | `{r['L4']}` | `{r['ptr_l3_copy']}` | `{r['ptr_l4_copy']}` | `{r['ptr_l3_rev']}` | {r['wall_s']} |")
        Path(ROOT/args.doc).write_text("\n".join(lines)+"\n")

if __name__=="__main__": main()
