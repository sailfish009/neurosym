;;; One 4x4 Sudoku arm; expects prepended config definitions:
;;; SD-ARM-ID, SD-T, SD-STEPS, SD-LR0, SD-DATA.
(tf-reset-flags)
(set *tf-causal* 0)
(set *tf-use-bias* 1)
(set *tf-c-attn* 1)
(define M (lat-make-model 16 4 12 24 SD-T 123))
(define PREP (sd-prepare SD-DATA))
(define TR (sd-train M PREP SD-STEPS SD-LR0))
(define MTR (car TR))
(emit "ARM-TRAIN" (list SD-ARM-ID SD-T SD-STEPS (car (cdr TR)) (car (cdr (cdr TR)))))
(emit "ARM-EVAL" (list SD-ARM-ID (sd-eval-heldout MTR SD-HELDOUT 16)))
(emit "ARM-ASSUR" (list SD-ARM-ID (sd-eval-assurance MTR SD-HELDOUT 16)))
(emit "ARM-DONE" SD-ARM-ID)
