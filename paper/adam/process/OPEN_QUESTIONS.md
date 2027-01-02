# Open questions for the owner (after the fifth relay, 2 January 2027)

Copied from the relay's state file, which is not versioned, before the working copy was removed from the school machine. Nothing below
has been decided; each item is the owner's to decide. Results of the relay: `harness/TRIED.md`, section "1 to 2 January 2027", and the
report's appendix "After the test".

1. **HIGGS (OpenML 42769) was used although `harness/closed.json` keeps it closed.** On 2 January the coordinator allowed its download in
   two briefs without checking `closed.json`; one agent (contra_rffbig) used the first 500,000 rows of the UCI/LIBSVM file. A checker found
   it; the figures were kept out of the report and out of the TRIED ranges. Mark HIGGS "opened" in `closed.json`, or choose a replacement
   task for the final test? `closed.json` is unchanged.
2. **Job environment of the private cluster tool.** It does not set `OPENBLAS_CORETYPE`, so jobs whose scripts import numpy or scipy
   before `adam/recognized/timing.py` ran OpenBLAS's generic kernels on the newer processors. Setting `OPENBLAS_CORETYPE=Haswell` there
   would fix future jobs (bit-exact replays of older runs then need the older setting). The report's seconds were re-timed with AVX2
   kernels where it mattered (TRIED.md, leg 10).
3. **Temporary files on a few cluster nodes.** Cancelled jobs of contra_rampath and contra_pathnewton may have left files in `/dev/shm`
   (an svmlight dump of tens of MB, small json files). They vanish at the next reboot; removing them earlier needs a job on those nodes.
4. **N1. A fix of `adam/recognized/stats.py`** (a reference without a certificate turns a gap into a tie) is written and tested, with
   identical outputs, in the exploration folder `explore/certguard/` outside the repository. It is not applied because the file is locked
   in `adam/bench/frozen_v2.json`. Amend the freeze to apply it, or leave it? Today no figure of the report rests on an uncertified
   reference (refcert, 1 January).
5. **N3. Block 8 of the final test** (published methods, "never the headline") was incomplete when the report's tables were made. A
   checked factual note is now in the appendix of tables and in the results section. The abstract clause ", not all of them on every
   task," after "that we ran" waits for the owner; the checker found it not needed for correctness.
6. **The proposal of a final test for ramp_v2** (`paper/adam/process/NEXT_TEST_PROPOSAL.md`): it spends closed data.
7. **History rewrite**: workstation names in four old commits and three tools quoting the hours of use; it needs a force push.
8. **Open work, not started**: contra_netpq's fresh seeds (network side; its plan is in `explore/contra_netpq/PROGRESS.md`, outside the
   repository; it needs free GPU cards).
