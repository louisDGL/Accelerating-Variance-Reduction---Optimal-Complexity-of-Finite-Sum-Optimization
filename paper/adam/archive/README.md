# Old versions of the report of the Adam study

Kept for the record only. The report to read is `paper/adam/report_adam.pdf`.

| File | Version | Why it was replaced |
|---|---|---|
| `report_2026-12-25_1000_ct-adam.pdf` | 25 December 2026, 10:00, 55 pages | It presents another method, CT-Adam (the matrix method), compared in passes over the data with 39 published methods at batch 128, on the 13 datasets that had served to design it. The time was not part of the comparison: measured afterwards, in compiled code, tuned Adam was faster than CT-Adam to the gap 1e-3 on 11 of 12 datasets (2.8 to 65 times on the ten dense ones). This method and its results are now in the appendix "The matrix method CT-Adam" of the report; it takes the final test under its own name. Sources: commit `e725572`. |
| `report_2026-12-25_2245_draft.pdf` | 25 December 2026, 22:45, 68 pages | First draft on the present method, Ramp, before its proofs on quadratic models were read again. **Two statements of its Section 4.5 are wrong as printed**: the first form of the mean gap after a part of the rows is twice too large, and the lower bound needs a random order of the rows. Both are corrected in the report. |
