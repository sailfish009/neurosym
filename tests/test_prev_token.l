;;; Hand-constructed previous-token attention head experiment (CPU, Q16).
;;; Token dims 0..3, position dims 4..7. Q uses pos dims; K permutes pos dims
;;; so score peaks when key pos = query pos - 1 (mod 4); V copies token dims;
;;; residual+LM head read token dims. Expected argmax at positions 1..3 = t-1.
(define PT-ONE TF-ONE)
(define-function pt-set (a r c cols v) (tf-set! a (+ (* r cols) c) v))
(define-function pt-zeros (n) (tf-new n))
(define-function pt-one-arr (n) (tf-one-array n))

(define-function pt-model ()
  (let* ((V 4) (D 8) (H 1) (DH 8) (FF 16) (MS 4)
         (tok (pt-zeros (* V D)))
         (pos (pt-zeros (* MS D)))
         (Wq (pt-zeros (* D D))) (Wk (pt-zeros (* D D)))
         (Wv (pt-zeros (* D D))) (Wo (pt-zeros (* D D)))
         (lg1 (pt-one-arr D)) (lb1 (pt-zeros D))
         (W1 (pt-zeros (* D FF))) (b1 (pt-zeros FF))
         (W2 (pt-zeros (* FF D))) (b2 (pt-zeros D))
         (lg2 (pt-one-arr D)) (lb2 (pt-zeros D))
         (fg (pt-one-arr D)) (fb (pt-zeros D))
         (head (pt-zeros (* V D)))
         (i 0))
    ;; token embedding: dims 0..3 one-hot
    (while (< i V)
      (pt-set tok i i D PT-ONE)
      (set i (+ i 1)))
    ;; position embedding: dims 4+t one-hot
    (set i 0)
    (while (< i MS)
      (pt-set pos i (+ 4 i) D PT-ONE)
      (set i (+ i 1)))
    ;; Wq: dims 4..7 identity; Wk: dims 4..7 cyclic shift +1
    (set i 0)
    (while (< i 4)
      (pt-set Wq (+ 4 i) (+ 4 i) D PT-ONE)
      (set i (+ i 1)))
    ;; Wk: input pos dim 4+i -> output pos dim 4+((i+1) mod 4)
    (set i 0)
    (while (< i 4)
      (let ((j (- (+ i 1) (* (/ (+ i 1) 4) 4))))
        (pt-set Wk (+ 4 j) (+ 4 i) D PT-ONE))
      (set i (+ i 1)))
    ;; Wv: token dims identity; Wo: 2.0 * token dims
    (set i 0)
    (while (< i 4)
      (pt-set Wv i i D PT-ONE)
      (pt-set Wo i i D (* 2 PT-ONE))
      (set i (+ i 1)))
    ;; LM head: token dims -> vocab rows identity
    (set i 0)
    (while (< i V)
      (pt-set head i i D PT-ONE)
      (set i (+ i 1)))
    (list 'tf-model V D H DH FF MS tok pos
          (list (list Wq Wk Wv Wo lg1 lb1 W1 b1 W2 b2 lg2 lb2))
          fg fb head)))

(define PT-M (pt-model))
(define PT-TOK (tf-array-of-list (list 0 1 2 3)))
(define PT-R (tf-forward PT-M PT-TOK))
(define PT-LOG (car PT-R))
(define PT-ATT (car (car (car (cdr PT-R)))))
(define-function pt-row-argmax (a off n) (tf-argmax a off n))
(emit "PT-ARGMAX"
      (list (pt-row-argmax PT-LOG 0 4) (pt-row-argmax PT-LOG 4 4)
            (pt-row-argmax PT-LOG 8 4) (pt-row-argmax PT-LOG 12 4)))
(emit "PT-ATT" (tf-vec-list PT-ATT 0 16))
