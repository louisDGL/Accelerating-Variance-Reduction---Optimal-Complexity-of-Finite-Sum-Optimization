# Audit of the integration engines and of the NIM target (auditor audit_integ, 24 December 2026)

Development results. A figure is passes + matrix passes to a relative gap of 1e-6 at b = 128, unless said otherwise. This note is written as the
audit goes; the verdicts at the top are updated.

## 0. To act on now
1. **No accounting fault found** in `_ig4.py`, `sd_lean.py` (`_sd_gate3.py`) or `_bp_nim.py` (Section 1; numerical and by reading).
2. **`_ig4.py` has no plain-Adam setting** (A5.1 (a)): as it stands it cannot carry the label strict. The merged file needs one documented setting
   of `run_few` itself that gives the iterates of `adam.py` (Section 3).
3. **The NIM target is not the best NIM**: with batches of 16 rows, which the paper allows, phishing falls from 9.02 to about 7.5 (two seeds, Section 2).
