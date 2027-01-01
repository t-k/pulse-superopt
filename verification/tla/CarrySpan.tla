---- MODULE CarrySpan ----
EXTENDS Naturals
CONSTANT Reset
VARIABLES lane, ref, carry, toggle
Init == /\ lane = 0
        /\ ref \in 0..1
        /\ carry = ref
        /\ toggle \in BOOLEAN
Step(s,h) == IF h = 1 THEN 1 - s ELSE IF toggle THEN s ELSE 0
Next == \E h \in 0..1 :
          /\ lane' = (lane + 1) % 16
          /\ ref' = Step(ref,h)
          /\ carry' = IF Reset /\ lane' = 0 THEN 0 ELSE Step(carry,h)
          /\ UNCHANGED toggle
Consistent == ref = carry
====
