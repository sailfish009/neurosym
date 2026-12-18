;;; CPU benchmark: medium transformer (V8 D16 H2 DH8 FF32 seq8 L2), 20 forwards.
(define BM-M (tf-random-model 8 16 2 8 32 16 2 9876))
(define BM-T (tf-array-of-list (list 0 1 2 3 4 5 6 7)))
(define BM-I 0)
(while (< BM-I 20) (tf-forward BM-M BM-T) (set BM-I (+ BM-I 1)))
(emit "BENCH-MEDIUM" BM-I)
