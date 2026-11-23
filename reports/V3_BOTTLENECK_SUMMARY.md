# V3 bottleneck summary

- Verified frozen V3 core **0.6128 Macro-F1**, against V2 **0.5784**.
- Oracle A **0.9943**, with **98.03%** tissue coverage. The forced-label scenarios span **0.7143–0.9071** and keep all in-mask Other false positives.
- Perfect Other-only correction **+0.1267**. Mask Other contamination **30.15%**. **55.0%** of these false positives are >5 mm inside.
- Within the fixed final recipe, λ2 vs λ0 is **+0.1205** by subject mean. On strict Mean+Std disagreements, spatial is correct **32.71%**, appearance **26.31%**.
- CSF boundary/interior miss rates **45.81% / 30.62%**. Most false-positive CSF comes from Other when comparing the two largest candidates.

**Prioritize a small, training-only binary tissue gate, with CSF-specific error tracking.**
**Then test a small appearance-versus-spatial disagreement rule only if its benefit survives nested and external evaluation.**

[Full diagnosis](V3_BOTTLENECK_DIAGNOSIS.md)
