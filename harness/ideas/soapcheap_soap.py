"""soapcheap (wave C, 1 January 2027): cheaper variants of SOAP (Vyas et al. 2024, arXiv 2409.11321) for the small GPT.

SOAP = Adam run in the eigenbasis of Shampoo's factors. Per hidden matrix G (m x n, stored with m >= n, batched by shape):
  L <- sb L + (1-sb) G G',  R <- sb R + (1-sb) G'G
  every f steps: QL, QR refreshed (first by eigh; afterwards one power step P Q and a QR decomposition, V re-sorted)
  G~ = QL' G QR;  M~ <- b1 M~ + (1-b1) G~;  V <- b2 V + (1-b2) G~^2
  W <- W - lr sqrt(1-b2^t)/(1-b1^t) QL [M~ / (sqrt V + eps)] QR' - lr wd W
Options that make it cheaper (all off by default = soapgpt's SOAP):
  os=1   one-sided: on a non-square matrix the large side is not rotated (QL = I, no m x m factor, no m x m QR);
         the Adam step is then diagonal along the large side (the "one-sided" variant the SOAP paper mentions for memory).
  sgn=1  sign update in the eigenbasis: U = sign(M~) instead of M~/(sqrt V + eps) (no V), scaled by `sgs` (an SPlus-like
         step; SPlus, Frans et al. 2025, arXiv 2506.07254, also averages iterates and uses a shape factor; not copied here).
  rq=1   the refresh's QR decomposition by shifted Cholesky-QR3 (batched Cholesky and triangular solves, fp32, TF32 off):
         Y = (P + mu I) Q with mu = 1e-3 trace(P) (cond(Y) <= 1001), Q = Y R^-1 with R'R = Y'Y (+ shift on the first pass).
         (Before 15:53 on 1 Jan: mu = 1e-3 trace/n and two plain passes; that version diverged at batch 16, f=2.)
         Same span and column order as Householder QR (exact arithmetic, up to the shift); Householder QR on batches of
         256x256 matrices cost ~10 ms per step here.
  nsq=c  step multiplied by c on non-square matrices (SPlus's 2/(m+n) gives .4 on 1024x256 relative to 256x256;
         Muon with its step halved on the tall layers gives .5 in update rms).
  tf32 for the fp32 products is switched by the caller (torch.backends.cuda.matmul.allow_tf32).
Result (small byte-level GPT, 4.85M parameters; measured 1 Jan 2027, fresh seeds 58-65, runs in the study folder explore/soapcheap):
  os=1, rq=1, f=2, TF32, batch 8, lr .002 costs 7.3 ms per step against 20.9 ms for plain SOAP on the same card, with the same
  choosing loss, but still needs about 2.5x NorMuon's seconds (0/7 seeds faster) and is even (8.2M tokens) or worse (16.4M)
  in tokens. No gain over NorMuon or over Muon with its step halved on the tall layers.
"""
import torch


def cholqr2(P, Q, shift=1e-3, passes=3):
    """Orthonormal factor of Y = (P + mu I) Q, mu = shift * trace(P) (so cond(Y) <= 1 + 1/shift), by shifted Cholesky-QR3
    (Fukaya, Kannan, Nakatsukasa, Yamamoto, Yanagisawa 2020): a first pass on Y'Y + s I with s = 11 (n^2 + n(n+1)) u ||Y||_F^2,
    then plain Cholesky-QR passes. Each pass keeps the nested column spans (R is triangular), as Householder QR does.
    Batched, fp32, TF32 off, no host synchronisation: a matrix whose factorisation fails keeps its old Q."""
    tf = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    n = P.shape[-1]
    eye = torch.eye(n, device=P.device)
    mu = shift * P.diagonal(dim1=-2, dim2=-1).sum(-1)
    Y = P @ Q + mu[:, None, None] * Q
    for k in range(passes):
        C = Y.mT @ Y
        if k == 0 and passes > 2:
            C = C + (11 * (n * n + n * (n + 1)) * 2.0 ** -24 * Y.square().sum((-2, -1)))[:, None, None] * eye
        Lc, info = torch.linalg.cholesky_ex(C)
        ok = (info == 0)[:, None, None] & torch.isfinite(Lc).all(-1, keepdim=True).all(-2, keepdim=True)
        Lc = torch.where(ok, Lc, eye.expand_as(Lc))
        Y = torch.where(ok, torch.linalg.solve_triangular(Lc.mT, Y, upper=True, left=False), Q)
    torch.backends.cuda.matmul.allow_tf32 = tf
    return Y


class SOAPC(torch.optim.Optimizer):
    def __init__(s, params, lr, b1=0.9, b2=0.95, sb=None, eps=1e-8, f=10, wd=0.0, os=0, sgn=0, sgs=1.0, nsq=1.0, rq=0):
        super().__init__(params, dict(lr=lr, b1=b1, b2=b2, sb=b2 if sb is None else sb, eps=eps, f=int(f), wd=wd,
                                      os=int(os), sgn=int(sgn), sgs=sgs, nsq=nsq, rq=int(rq)))
        s.gs = None

    @torch.no_grad()
    def step(s):
        g = s.param_groups[0]
        if s.gs is None:
            s.gs = {}
            for p in g['params']:
                tr = p.shape[0] < p.shape[1]
                key = (max(p.shape), min(p.shape))
                s.gs.setdefault(key, dict(ps=[], tr=[]))
                s.gs[key]['ps'].append(p)
                s.gs[key]['tr'].append(tr)
        b1, b2, sb, eps, f, lr, wd = g['b1'], g['b2'], g['sb'], g['eps'], g['f'], g['lr'], g['wd']
        for key, st in s.gs.items():
            G = torch.stack([(p.grad.mT if tr else p.grad).float() for p, tr in zip(st['ps'], st['tr'])])
            m, n_ = G.shape[-2], G.shape[-1]
            one = bool(g['os']) and m > n_
            GtG = G.mT @ G
            GG = None if one else G @ G.mT
            if 'R' not in st:
                st['R'] = (1 - sb) * GtG
                st['QR'] = torch.linalg.eigh(st['R'])[1].flip(-1)
                if not one:
                    st['L'] = (1 - sb) * GG
                    st['QL'] = torch.linalg.eigh(st['L'])[1].flip(-1)
                st['M'] = torch.zeros_like(G)
                if not g['sgn']:
                    st['V'] = torch.zeros_like(G)
                st['t'] = 0
                continue
            st['t'] += 1
            t = st['t']
            QR, M = st['QR'], st['M']
            QL = None if one else st['QL']
            Gt = (G if one else QL.mT @ G) @ QR
            M.lerp_(Gt, 1 - b1)
            if g['sgn']:
                U = M.sign()
                a = lr * g['sgs']
            else:
                V = st['V']
                V.mul_(b2).addcmul_(Gt, Gt, value=1 - b2)
                U = M / (V.sqrt() + eps)
                a = lr * (1 - b2 ** t) ** 0.5 / (1 - b1 ** t)
            N = (U if one else QL @ U) @ QR.mT
            if m != n_:
                a = a * g['nsq']
            for i, (p, tr) in enumerate(zip(st['ps'], st['tr'])):
                nn_ = N[i].mT if tr else N[i]
                p.add_(nn_.to(p.dtype), alpha=-a)
                if wd:
                    p.mul_(1 - lr * wd)
            st['R'].lerp_(GtG, 1 - sb)
            if not one:
                st['L'].lerp_(GG, 1 - sb)
            if t % f == 0:
                Mo = (M if one else QL @ M) @ QR.mT  # back to the original basis with the old eigenvectors
                V = st.get('V')
                if not one:
                    P = st['L']
                    ev = ((P @ QL) * QL).sum(-2)
                    idx = torch.argsort(ev, dim=-1, descending=True)
                    QL = QL.gather(-1, idx[:, None, :].expand(-1, m, -1))
                    if V is not None:
                        V = V.gather(-2, idx[:, :, None].expand(-1, -1, n_))
                    QL = cholqr2(P, QL) if g['rq'] else torch.linalg.qr(P @ QL)[0]
                    st['QL'] = QL
                P = st['R']
                ev = ((P @ QR) * QR).sum(-2)
                idx = torch.argsort(ev, dim=-1, descending=True)
                QR = QR.gather(-1, idx[:, None, :].expand(-1, n_, -1))
                if V is not None:
                    V = V.gather(-1, idx[:, None, :].expand(-1, m, -1))
                    st['V'] = V
                QR = cholqr2(P, QR) if g['rq'] else torch.linalg.qr(P @ QR)[0]
                st['QR'] = QR
                st['M'] = (Mo if one else QL.mT @ Mo) @ QR
