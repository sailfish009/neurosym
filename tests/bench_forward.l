;;; CPU forward benchmark: N forward passes of tiny Q16 transformer.
(define B-M (tf-random-model 4 8 2 4 16 8 1 12345))
(define B-TOK (tf-array-of-list (list 0 1 2 3)))
(define B-N 100)
(define B-I 0)
(while (< B-I B-N)
  (tf-forward B-M B-TOK)
  (set B-I (+ B-I 1)))
(emit "BENCH-DONE" B-N)
