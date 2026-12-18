# Diagnosis — why T>=2 loop training collapses (maru_neural_v0.0006)

Question: corrected v5/v6 sweeps learn at T=1 (unsound 14.2%, blank
135/256, wrong_elim .876, sol_keep .566) while T=2/4/8 models collapse to
all-negative logits (deduced 1024, unsound 256, blank 0). Find the cause.

## Ruled out: gradient/eval implementation bugs
- `G-LAT-GRAD`: FD max 1791 Q16 (T2 H2 loop-avg test `G-LAT-MULTI-GRAD`: 943).
- Actual v5 shape (S16 C4 D16 FF32 H2 T2 loop-avg1, seed123) selected-param
  FD check (`/tmp/fd_v5.l`): Win, layer Wq (head0/head1/head15), W1, loop-LN
  gamma, bceW/ceW/confW all match finite differences (pairs e.g. Win
  -5149/-5920, bceW -129721/-130048, ceW 188322/188064).
- Forward/eval path identical: `lat-forward-cache` vs `lat-model-with-t` vs
  `sd-predict` on the same fixed state give identical target/non-target logit
  sums (`CMP-F1..M2`, `CMP-PRED` all -690787 / -4119873).
- Detaching loop-to-loop hidden gradient (`*lat-detach-loops* 1`) and
  first-loop-only supervision (`*lat-active-loops* 1`) at lr655 still
  oscillate/collapse; cause is not BPTT chaining itself.

## Direct evidence: optimization instability at high lr, amplified by T
Constant-lr trajectories on the 4-puzzle train subset (D16 FF32 H2 avg1 T2,
eval tuple valid/deduced/unsound/puzzuns/solved/blank):
- lr655: step200 blank22 -> 400 blank0 -> 600 blank7 -> 800 blank0 ->
  1000 blank0 (oscillates between partial learning and all-eliminate).
- lr328: 200:21 -> 400:14 -> 600:4 -> 800:0 -> 1000:6 (oscillates).
- lr164: 200:20 -> 400:26 -> 600:29 -> 800:31 -> 1000:32,
  solved4/4, deduced96/unsound0 (monotone convergence).
- lr82: 200:6 -> 400:24 -> 600:25 -> 800:28 -> 1000:28 (slower but stable).
T2 weight decay (AdamW factor 1-lr*0.1) at lr655 improves T2 from collapse
to blank20 (still unsolved), while T4/T8 at lr655 remain collapse
(blank0): regularization helps, lr is primary.

Stability threshold scales with T (4-puzzle train subset, 600 steps, H2
loop-avg, lr constant):
- lr164: T1 solved4/4 blank32; T2 blank29 solved1; T4 blank2; T8 blank0.
- T4 lr82 blank10; lr41 blank17 (slowly improving).
- T8 lr41 blank5, lr20 blank5 (slow).
Again not a hard architectural impossibility; higher T needs a smaller
effective step size.

## Mechanism interpretation
The model is a weight-tied layer unrolled T times; the effective loss
sensitivity/curvature along shared parameters increases with T, while the
optimizer has no global gradient clipping, no weight-decay/EMA, no
warmup/cosine, and lr0=655 Q16 (0.01) is ~3.3x the LDT reference lr3e-3
(Q16 ~197). Per-element Adam ratio clamp ±4 still lets updates saturate and
oscillate between over-elimination (all-negative logits, loss ~ln2
baseline) and partial clue/blank learning. The T=2 stable lr found here
(164 Q16 ~0.0025) is close to the reference 0.003; T1 tolerated the higher
lr because there is no composition amplification.
Evidence for weight growth under high lr: at step150 T2 Wq max ~91k vs T1
~42k, gradient max ~55k-73k across arms; weights/activations grow until
logits collapse.

## Fix direction (not yet claimed fixed)
1. Use reference-scale lr (~164 Q16 or lower, scaled with T), warmup +
   cosine decay, global gradient norm clipping, AdamW weight decay.
2. Optionally add per-loop residual scaling/stabilization or layerwise
   parameterization; evaluate stability on train subset before prereg.
3. Then rerun pre-registered loop scaling with the new optimizer; report
   T1/T2/T4/T8 under the same lr policy and include lr-sensitivity control.

## Re-check (user challenge): prior "lr only" diagnosis was incomplete
Controlled 16-train-puzzle T2 runs (1500 steps, D16 FF32 H2) falsified the
single-cause lr claim and identified the dominant factor:
- `*lat-loop-avg* 0` (unscaled gradients), lr655: deducted 397/unsound 21
  (rates 329/397 sound), blank 105/128, solved 4/16, loss 716k.
- `*lat-loop-avg* 1` (gradient divided by T), lr655: collapsed (ded512/uns128/
  blank0/loss2.8M); lr164 also collapsed (blank0); lr1310 oscillated
  (blank39 at800 -> 0 at1200). D/H changes did not rescue avg1.
- Decisive control: forward loss still averaged (`*lat-loop-avg* 1`) but
  backward gradient unscaled (`*lat-bwd-no-avg* 1`, lr655) reproduces the
  avg0 trajectory exactly (blank 18->46->60 at steps 400/800/1200, same
  deduced 484/428/434, unsound 109/78/67). Therefore the averaged loss math
  is fine; the failure comes from feeding 1/T-scaled gradients into the Q16
  Adam kernel.
- One-step Adam probe from identical init/state: gradients are exactly
  ~half (Win max 273931 vs 136942, bceW max 689885 vs 344944), but after one
  Adam step Wq update total-abs differs by 16181 over 256 elements
  (~10% of the update norm 158076 vs156593), Win/bceW updates differ <0.4%.
  Layer projection gradients are tiny (~300 Q16 raw max); halving pushes many
  entries near the vv-increment quantization threshold (`q16_mul(66, gs^2)`
  truncates), so Q16 Adam is not gradient-scale invariant.
- Even avg0 is not fully stable: lr328 collapsed after step1000 (blank44->0),
  lr655 oscillated but learned partially; lr164 improved monotonically
  20->43->64/128 at1200; lr82 slower 7->19->36. Weight decay at lr655 helped
  T2 on4 (blank20/32) but not T4/T8. So loop training also needs lower lr and
  regularization, as reference LDT uses lr3e-3 (~Q16 197), AdamW wd0.1,
  grad clip1.0, warmup/cosine.
Corrected conclusion: two causes compound: (1) Q16 Adam scale sensitivity
made 1/T-averaged gradients quantize/quasi-freeze and collapse; (2) repeated
tie-unrolled loops need lower lr + clipping/decay/warmup. The earlier
"lr only" statement is superseded by this controlled result.

## Solution validated on train subsets (gradient precision + lower lr)
Root fix: restore Q16 Adam gradient precision by scaling small gradients up
before Adam (`*lat-grad-boost*` Q16; default 65536=1.0 for FD gates), and
lower lr to reference scale.

Validated diagnostics (16 train puzzles for T2; 4-puzzle train subset for
T4/T8; 1200/600 steps, D16 FF32 H2 loop-avg1, corrected flags):
- T2, avg1, lr164, boost4 (Q16 262144): at 1200 steps deduced391/unsound14
  (3.6%), blank 113/128 (88%), solved 6/16, loss357k. boost8/16 (effective
  avg gradients 4x/8x) gave blank106-107/128. Before fix avg1 collapsed to
  blank0 at lr164.
- T4, lr164, boost4, 600 steps: deduced97/unsound1, blank31/32, solved3/4
  (near-perfect); lr82 boost4: blank27/32, unsound4.
- T8, lr164 boost4, 600 steps: deduced109/unsound16, blank16/32; lr82
  boost4: deduced100/unsound7 (~6.5% unsound), blank25/32.
- Avg0 lr164 (no boost) gave only blank64/128 at1200; boost fixes both
  scale isotropy and convergence quality.

Recommended training configuration (next prereg v7):
1. `*lat-loop-avg* 1`, `*lat-grad-boost* 262144` (4x; effective Q16
   gradient with T-loop average `4/T * sum`, so T2=2x, T4=1x, T8=0.5x sum;
   alternatively scale boost with T so effective gradient is constant ~2-4x
   sum while checking Adam overflow limit).
2. lr0 around 164 Q16 (~0.0025), plus warmup/cosine; T8 may need lr~82.
3. Global gradient norm clipping (reference 1.0), AdamW weight decay 0.1
   (already helps T2 at lr655 on 4-puzzle test).
4. Future kernel option: adaptive power-of-two gradient normalization inside
   Q16 Adam to make it strictly scale-invariant (no manual boost).
