import json, glob, collections, os
H = os.path.dirname(os.path.abspath(__file__)); A = collections.defaultdict(list)
for f in glob.glob(H + '/out/diag*.json'):
    for l in open(f):
        r = json.loads(l); A[r['problem'], r['lam'], r['arm']].append(r)
at = lambda q, x: next(("%.1e" % p[1] for p in q if p[0] >= x), '.')
for k in sorted(A):
    for r in sorted(A[k], key=lambda r: r['seed']):
        q = r['points']; print(*k, 's%d' % r['seed'], r['status'][:24], '%.1fp +%.1f %du %.0fs' % (q[-1][0], r['matrix'], q[-1][3], r['seconds']), 'gap at 4 8 12 16 20 30 40 50:', *[at(q, x) for x in (4, 8, 12, 16, 20, 30, 40, 50)], '| shortened %d theta %.2f reread %.1f' % (r['report']['shortened'], r['report']['theta'], r['report']['reread']))
