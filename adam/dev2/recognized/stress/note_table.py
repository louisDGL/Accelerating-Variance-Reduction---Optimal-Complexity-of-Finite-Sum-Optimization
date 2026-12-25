#!/usr/bin/env python3
"""Compact table of the note: one line per problem, the two values of lam separated by ' ; '."""
import stress_table as T, stress_sets2 as S
C = {c.c[:2]: c for c in T.cells(128)}
print("| problem | n | d | K | D | regime | ct: seeds at 1e-6 | ct counted passes to 1e-3 | Adam to 1e-3 | ct counted passes to 1e-6 (gradient passes) | SAGA to 1e-6 | L-BFGS to 1e-6 | seconds to 1e-3: ct, Adam | seconds to 1e-6: ct, SAGA, L-BFGS |\n" + "|" + "---|" * 14)
for shape in (0, 1):
    print("| **" + ("wide shape, D > 1024" if shape else "matrix shape, D <= 1024") + "** |" + " |" * 13)
    for s in S.SETS:
        a = [C[s, l] for l in ("main", "ill") if (s, l) in C]
        if not a or ((a[0].K - 1) * a[0].d > 1024) != shape: continue
        j = lambda f: " ; ".join(f(c) for c in a); g = lambda m, t, w="grads", f="%.1f": j(lambda c: T.s(c.get(m, t, w), f)); c = a[0]
        sec = lambda t, ms: j(lambda c: ", ".join(T.s(c.get(m, t, "sec"), "%.2g") for m in ms))
        print(f"| {s[3:] if s[:2] == 'st' else s[3:] + ' (h)'} | {c.n} | {c.d} | {c.K} | {(c.K-1)*c.d} | {S.SETS[s][2]} | {j(lambda c: c.seeds('ct1', '1e-6'))} | {g('ct1','1e-3','count')} | {g('adam','1e-3')} | "
              + j(lambda c: f"{T.s(c.get('ct1','1e-6','count'))} ({T.s(c.get('ct1','1e-6','grads'))})") + f" | {g('saga','1e-6')} | {g('lbfgs','1e-6')} | {sec('1e-3', ('ct1','adam'))} | {sec('1e-6', ('ct1','saga','lbfgs'))} |")
