;;; One LDT-state arm; expects prepended config:
;;; LDT-ARM-ID, LDT-T, LDT-STEPS, LDT-LR0, LDT-DATA.
(tf-reset-flags)
(set *tf-causal* 0)
(set *tf-use-bias* 1)
(set *lat-skip-on-conflict* 0)
(set *tf-c-attn* 1)
(define M (lat-make-model 16 4 12 24 LDT-T 123))
(define VALID (ldt-valid-records LDT-DATA))
(define TR (ldt-train M VALID LDT-STEPS LDT-LR0))
(define MTR (car TR))
(emit "LDT-ARM-TRAIN" (list LDT-ARM-ID LDT-T LDT-STEPS (car (cdr TR)) (car (cdr (cdr TR)))))
(emit "LDT-ARM-EVAL" (list LDT-ARM-ID (ldt-eval-deduction MTR SD-HELDOUT 16)))
(emit "LDT-ARM-DONE" LDT-ARM-ID)
