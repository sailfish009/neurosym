;;; G-LAT-GRAD: finite-difference check for looped bidirectional lattice model.
(tf-reset-flags)
(set *tf-use-bias* 1)
(set *tf-c-attn* 1)
(set *lat-heads* 2)
(set *lat-loop-avg* 1)
(set *tf-causal* 0)
(define S 4) (define C 2) (define D 4) (define FF 8) (define T 2)
(define M (lat-make-model S C D FF T 123))
(define X (lat-make-input S C 7))
(define Y (lat-make-bits (* S C) 9))
(define CEY (lat-make-ce-targets S C 11))
(define CY 0)
(define B (lat-backward M X Y CEY CY 1))
(define-function lat-arr (m field k)
  (if (= field 7) (tf-nth (tf-nth m 7) k) (tf-nth m field)))
(define-function lat-garr (b field k)
  (cond ((= field 6) (tf-nth b 1))
        ((= field 7) (tf-nth (tf-nth b 2) k))
        ((= field 8) (tf-nth b 3))
        ((= field 9) (tf-nth b 4))
        ((= field 10) (tf-nth b 5))
        ((= field 11) (tf-nth b 6))
        ((= field 12) (tf-nth b 7))
        ((= field 13) (tf-nth b 8))
        ((= field 14) (tf-nth b 9))
        (true (tf-nth b 10))))
(define-function lat-fd (m b field k idx h)
  (let* ((w (lat-arr m field k))
         (ga (lat-garr b field k))
         (orig (tf-ref w idx))
         (lp (begin (tf-set! w idx (+ orig h))
                    (tf-nth (lat-forward-cache m X Y CEY CY 1) 0)))
         (lm (begin (tf-set! w idx (- orig h))
                    (tf-nth (lat-forward-cache m X Y CEY CY 1) 0)))
         (an (tf-ref ga idx)))
    (tf-set! w idx orig)
    (list an (tf-qdiv (- lp lm) (* 2 h)))))
(define H 1024)
(define CHECKS (list
  (lat-fd M B 6 0 0 H)
  (lat-fd M B 6 0 3 H)
  (lat-fd M B 7 0 0 H)   ; layer Wq
  (lat-fd M B 7 6 5 H)   ; layer W1
  (lat-fd M B 7 8 0 H)   ; layer W2
  (lat-fd M B 7 7 0 H)   ; layer b1
  (lat-fd M B 8 0 0 H)   ; loop LN gamma
  (lat-fd M B 9 0 0 H)   ; loop LN beta
  (lat-fd M B 10 0 0 H)  ; bceW
  (lat-fd M B 11 0 0 H)  ; bceB
  (lat-fd M B 12 0 0 H)  ; ceW
  (lat-fd M B 13 0 0 H)  ; ceB
  (lat-fd M B 14 0 0 H)  ; confW
  (lat-fd M B 15 0 0 H))) ; confB
(define-function lat-abs (x) (if (< x 0) (- 0 x) x))
(define-function lat-err (p) (lat-abs (- (car p) (car (cdr p)))))
(define-function lat-maxerr (xs m)
  (if (not (pair? xs)) m
      (let ((e (lat-err (car xs))))
        (lat-maxerr (cdr xs) (if (> e m) e m)))))
(emit "LAT-FD-CHECKS" CHECKS)
(emit "LAT-FD-MAX" (lat-maxerr CHECKS 0))
(emit "LAT-FD-OK" (< (lat-maxerr CHECKS 0) 16384))
