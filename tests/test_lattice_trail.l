;;; G-LAT-TRAIL: packed [16x4] candidate grid + threshold elimination + trail rollback.
(define G (lat-grid-new))
(lat-init-mask G)
(define SCORE (LATSTATE-new LAT-S LAT-C 1))
(LATSTATE-fill! SCORE 'alive 100)
;; initial alive = 16*4 = 64
(emit "LAT-INIT" (list (lat-total-alive G) (lat-cell-alive-count G 0)))
;; threshold scores: cell0 keeps channels 0,1; others keep all
(let ((c 0))
  (while (< c LAT-C)
    (LATSTATE-set! SCORE 0 c 0 'alive (if (< c 2) 100 10))
    (set c (+ c 1))))
(define MARK (trail-mark))
(define ELIM (lat-eliminate! G SCORE 50))
(emit "LAT-ELIM" (list ELIM (lat-cell-alive-count G 0) (lat-total-alive G) (trail-count)))
;; branch cell0 to channel1 then rollback
(lat-branch! G 0 1)
(emit "LAT-BRANCH" (list (lat-cell-alive-count G 0) (lat-ref G 0 1) (lat-ref G 0 0) (lat-total-alive G)))
(trail-rollback MARK)
(emit "LAT-ROLLBACK" (list (trail-count) (lat-cell-alive-count G 0) (lat-ref G 0 0) (lat-ref G 0 1) (lat-total-alive G)))
;; second branch/commit to verify commit semantics
(define MARK2 (trail-mark))
(lat-branch! G 0 2)
(emit "LAT-BRANCH2" (list (lat-cell-alive-count G 0) (lat-ref G 0 2)))
(trail-commit MARK2)
(emit "LAT-COMMIT" (list (trail-count) (lat-cell-alive-count G 0) (lat-ref G 0 2)))
