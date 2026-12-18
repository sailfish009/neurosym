;;; CPU benchmark: tiny transformer (V4 D8 H2 DH4 FF16 seq4 L1), 200 forwards.
(define BS-M (tf-random-model 4 8 2 4 16 8 1 12345))
(define BS-T (tf-array-of-list (list 0 1 2 3)))
(define BS-I 0)
(while (< BS-I 200) (tf-forward BS-M BS-T) (set BS-I (+ BS-I 1)))
(emit "BENCH-SMALL" BS-I)
