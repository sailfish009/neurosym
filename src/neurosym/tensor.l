;;; tensor.l — neurosym_v0.0007: Q16 tensors on maru_v0.0005 opaque i64
;;; <memory-block> elements, with C kernels for matvec/linear-bwd/softmax/
;;; layernorm/adam and Lisp fallbacks for scalar/elementwise operations.
(define TF-ONE 65536)
(define TF-PI 0)
(define *tf-nobias* (memory-block 8))
(define *tf-use-bias* 0) ; v0.0003 baseline effectively ignored bias (pair? <array> false)
(define *tf-att-topk* 0)   ; 0=dense softmax; k>0=masked top-k softmax
(define *tf-ffn-mode* 0)   ; 0=ReLU FFN; 1=width-0 FFN
(define *tf-pos-mode* 0)   ; 0=absolute learned; 1=none; 2=static relative recency bias
(define *tf-att-ste* 0)    ; 1=hard top-1 forward with dense softmax backward surrogate
(define *tf-ffn-topm* 2)   ; sparse KV-memory FFN active slots (mode 2)
(define *tf-adam-eps* 0)   ; Adam denominator epsilon floor (Q16; 0 uses C fast path)
(define *tf-att-score-mode* 0) ; 0=dot product; 1=content-key -||q-k||_1 scaled
(define *tf-att-rel-learn* 0)  ; 1=per-head learned relative offset bias
(define *tf-causal* 1)        ; 1=causal decoder mask; 0=bidirectional lattice attention
(define *tf-c-attn* 0)        ; 1=maru_v0.0004 C attention/LN-bwd fast path
(define *tf-rel-bias-arr* ())
(define *tf-rel-bias-grad* ())
(define *tf-rel-bias-m* ())
(define *tf-rel-bias-v* ())
(define *tf-rel-maxseq* 16)
(mb-zero *tf-nobias* 0 8)

;;; tensor = (tf-buf <memory-block> len); wrapper fixes memory-block size=0 in v0.0003
(define-function tf-new (n)
  (let* ((nn (if (< n 0) 0 n)) (b (memory-block (* nn 8))))
    (if (> nn 0) (mb-zero b 0 (* nn 8)))
    b))
(define-function tf-mb (a) a)
(define-function tf-len (a) (/ (memory-block/length a) 8))
(define-function tf-ref (a i) (mb-typed-load (tf-mb a) (* i 8) 8))
(define-function tf-set! (a i v) (mb-typed-store (tf-mb a) (* i 8) 8 v))
(define-function tf-copy (a)
  (let* ((n (tf-len a)) (out (tf-new n)))
    (if (> n 0) (mb-copy-range (tf-mb out) 0 (tf-mb a) 0 (* n 8)))
    out))
(define-function tf-fill! (a n v)
  (let ((i 0)) (while (< i n) (tf-set! a i v) (set i (+ i 1))) a))

(define-function tf-rev (xs out)
  (if (not (pair? xs)) out (tf-rev (cdr xs) (cons (car xs) out))))
(define-function tf-append (xs ys)
  (if (not (pair? xs)) ys (cons (car xs) (tf-append (cdr xs) ys))))
(define-function tf-append1 (xs x)
  (if (not (pair? xs)) (list x) (cons (car xs) (tf-append1 (cdr xs) x))))
(define-function tf-nth (xs n)
  (if (= n 0) (car xs) (tf-nth (cdr xs) (- n 1))))

(define-function tf-qmul (a b) (mb-q16-mul a b))
(define-function tf-qdiv (a b) (mb-q16-div a b))

;;; Q16 exp(x), x in Q16 (clamped to [-8,8]); kept for scalar loss math.
(define-function tf-exp (x)
  (let ((t (if (< x -524288) -524288 (if (> x 524288) 524288 x))))
    (let* ((tt (/ t 8))
           (sum TF-ONE) (term TF-ONE) (k 1))
      (while (<= k 10)
        (set term (tf-qmul term tt))
        (set term (/ term k))
        (set sum (+ sum term))
        (set k (+ k 1)))
      (set sum (tf-qmul sum sum))
      (set sum (tf-qmul sum sum))
      (set sum (tf-qmul sum sum))
      sum)))

(define-function tf-sqrt (x)
  (if (<= x 0) 0
      (let ((g TF-ONE) (i 0))
        (while (< i 12)
          (set g (/ (+ g (tf-qdiv x g)) 2))
          (set i (+ i 1)))
        g)))
(define-function tf-invsqrt (n)
  (let ((r (tf-sqrt (* n TF-ONE))))
    (if (= r 0) 0 (tf-qdiv TF-ONE r))))

;;; softmax via maru v0.0003 C kernel (matches Maru tf-softmax bit-for-bit).
(define-function tf-softmax (scores n)
  (let ((out (tf-new n)))
    (mb-q16-softmax (tf-mb out) 0 (tf-mb scores) 0 n)
    out))

(define-function tf-att-softmax (scores n)
  (let ((k *tf-att-topk*))
    (if (or (<= k 0) (>= k n))
        (tf-softmax scores n)
        (let* ((top (tf-new (* 2 k))) (sel (tf-new k)) (out (tf-new n)) (i 0))
          (mb-q16-topk (tf-mb scores) 0 n k (tf-mb top) 0)
          (while (< i k)
            (tf-set! sel i (tf-ref top (+ (* 2 i) 1)))
            (set i (+ i 1)))
          (let ((probs (tf-softmax sel k)))
            (tf-fill! out n 0)
            (set i 0)
            (while (< i k)
              (tf-set! out (tf-ref top (* 2 i)) (tf-ref probs i))
              (set i (+ i 1))))
          out))))

;;; Static relative positional recency bias (variant pos mode 2).
(define-function tf-rel-bias (d)
  (if (= d 0) 0
      (if (= d 1) 65536
          (if (= d 2) 32768
              (if (= d 3) 16384 0)))))

;;; Sparse KV-memory FFN mask: top-m positive pre-activations per token.
(define-function tf-ffn-mask (pre poff FF m mask)
  (tf-fill! mask FF 0)
  (let ((top (tf-new (* 2 (if (< m 1) 1 m)))))
    (mb-q16-topk (tf-mb pre) poff FF (if (< m FF) m FF) (tf-mb top) 0)
    (let ((k (if (< m FF) m FF)) (i 0))
      (while (< i k)
        (let* ((idx (tf-ref top (* 2 i))) (v (tf-ref top (+ (* 2 i) 1))))
          (if (> v 0) (tf-set! mask idx 1)))
        (set i (+ i 1)))))
  mask)

;;; LayerNorm via C kernel.
(define-function tf-layernorm (x off n gamma beta out ooff)
  (mb-q16-layernorm (tf-mb out) ooff (tf-mb x) off (tf-mb gamma) 0 (tf-mb beta) 0 n)
  out)

;;; Matrix-vector via C kernel; bias is () or tensor at offset 0.
(define-function tf-matvec (W x ioff rows cols bias out ooff)
  ;; v0.0003 baseline ignored bias because (pair? <array>) is false; preserve
  ;; that bit-for-bit when *tf-use-bias*=0; set 1 to enable bias as a variant.
  (if (and (= *tf-use-bias* 1) (not (equal bias ())))
      (mb-q16-matvec (tf-mb out) ooff (tf-mb W) 0 (tf-mb x) ioff rows cols (tf-mb bias) 0)
      (mb-q16-matvec (tf-mb out) ooff (tf-mb W) 0 (tf-mb x) ioff rows cols *tf-nobias* -1))
  out)

(define-function tf-add-row (dst doff src soff n)
  (let ((i 0)) (while (< i n)
    (tf-set! dst (+ doff i) (+ (tf-ref dst (+ doff i)) (tf-ref src (+ soff i))))
    (set i (+ i 1))))
  dst)

(define-function tf-vec-list (a off n)
  (let ((i 0) (out ()))
    (while (< i n)
      (set out (tf-append1 out (tf-ref a (+ off i))))
      (set i (+ i 1)))
    out))

(define-function tf-argmax (a off n)
  (let ((bi 0) (bv -999999999) (i 0))
    (while (< i n)
      (if (> (tf-ref a (+ off i)) bv)
          (begin (set bv (tf-ref a (+ off i))) (set bi i)))
      (set i (+ i 1)))
    bi))

;;; ---- v0.0004 additions: C-kernel backward helpers ----
(define-function tf-zero! (a n) (let ((i 0)) (while (< i n) (tf-set! a i 0) (set i (+ i 1))) a))
(define-function tf-llength (xs)
  (if (not (pair? xs)) 0 (+ 1 (tf-llength (cdr xs)))))
(define-function tf-is-zero? (a n)
  (let ((i 0) (ok true))
    (while (< i n)
      (if (!= (tf-ref a i) 0) (set ok false))
      (set i (+ i 1)))
    ok))

(define-function tf-ln (x)
  (if (<= x 0) -999999999
      (let ((m x) (k 0) (i 0))
        (while (>= m (* 2 TF-ONE)) (set m (/ m 2)) (set k (+ k 1)))
        (while (< m (/ TF-ONE 2)) (set m (* m 2)) (set k (- k 1)))
        (let* ((z (tf-qdiv (- m TF-ONE) (+ m TF-ONE)))
               (z2 (tf-qmul z z))
               (term z) (sum z) (pow z))
          (set i 1)
          (while (< i 24)
            (set pow (tf-qmul pow z2))
            (set term (tf-qdiv pow (* (+ (* 2 i) 1) TF-ONE)))
            (set sum (+ sum term))
            (set i (+ i 1)))
          (+ (* (* 2 sum) 1) (* k 45426))))))

(define-function tf-linear-bwd (W x dout rows cols dx dW)
  (mb-q16-linear-bwd (tf-mb W) 0 (tf-mb x) 0 (tf-mb dout) 0 rows cols (tf-mb dW) 0 (tf-mb dx) 0)
  dx)

;;; LayerNorm backward: C kernel when *tf-c-attn*=1, else Lisp fallback.
(define-function tf-layernorm-bwd-lisp (x off n gamma beta dout doff dgamma dbeta dx doffx)
  (let ((sum 0) (i 0))
    (while (< i n)
      (set sum (+ sum (tf-ref x (+ off i))))
      (set i (+ i 1)))
    (let* ((mean (/ sum n)) (var 0))
      (set i 0)
      (while (< i n)
        (let ((d (- (tf-ref x (+ off i)) mean)))
          (set var (+ var (tf-qmul d d))))
        (set i (+ i 1)))
      (let* ((den (tf-sqrt (+ (/ var n) 64))) (inv (tf-qdiv TF-ONE (if (= den 0) 1 den)))
             (invn (/ TF-ONE n))
             (sum-dxh 0) (sum-dxh-xh 0))
        (set i 0)
        (while (< i n)
          (let* ((xhat (tf-qmul (- (tf-ref x (+ off i)) mean) inv))
                 (g (tf-ref dout (+ doff i))))
            (tf-set! dgamma i (+ (tf-ref dgamma i) (tf-qmul g xhat)))
            (tf-set! dbeta i (+ (tf-ref dbeta i) g))
            (let ((dxh (tf-qmul g (tf-ref gamma i))))
              (set sum-dxh (+ sum-dxh dxh))
              (set sum-dxh-xh (+ sum-dxh-xh (tf-qmul dxh xhat)))))
          (set i (+ i 1)))
        (let ((fac (tf-qmul inv invn)))
          (set i 0)
          (while (< i n)
            (let* ((xhat (tf-qmul (- (tf-ref x (+ off i)) mean) inv))
                   (dxh (tf-qmul (tf-ref dout (+ doff i)) (tf-ref gamma i)))
                   (term (- (- (* n dxh) sum-dxh) (tf-qmul xhat sum-dxh-xh))))
              (tf-set! dx (+ doffx i)
                       (+ (tf-ref dx (+ doffx i)) (tf-qmul fac term))))
            (set i (+ i 1)))))))
  dx)
(define-function tf-layernorm-bwd (x off n gamma beta dout doff dgamma dbeta dx doffx)
  (if (= *tf-c-attn* 1)
      (begin
        (mb-q16-ln-bwd (tf-mb x) off n (tf-mb gamma) 0 (tf-mb dout) doff
                       (tf-mb dgamma) 0 (tf-mb dbeta) 0 (tf-mb dx) doffx)
        dx)
      (tf-layernorm-bwd-lisp x off n gamma beta dout doff dgamma dbeta dx doffx)))

(define-function tf-add-grad! (dst src n)
  (let ((i 0))
    (while (< i n)
      (tf-set! dst i (+ (tf-ref dst i) (tf-ref src i)))
      (set i (+ i 1)))
    dst))
