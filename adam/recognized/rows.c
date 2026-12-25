/* Published stochastic methods that visit one row at a time (the explicit ones also eight), compiled, dense data (sources, constants, driver: rows.py).
   Problem: F(W) = (1/n) sum_i loss_i(W x_i) + (lam/2)|W|^2, softmax loss; K = 1 here means two classes with one row w kept (W = (-w, w), p = 1/(1 + exp(-2 w.x))).
   Coordinates: the columns of X are already multiplied by D = sqrt(M), so the ridge is (lam/2) sum_c M_c w_c^2, and every step is taken in the metric P = I - a u u' (a = 0: none): a gradient G becomes G P,
   the squared norm of a row is x2 = x'Px, Xp holds the rows x'P.  plain = 1: the data as given (M = 1, a = 0, Xp = X): shorter loops, same iterates up to rounding.
   R: double, or float with -DSINGLE (rows, iterates, tables, softmax and row equations of three classes or more; the other scalars of a visit are always double). The row equations are solved until the last Newton
   step is below tol. rows.py fills the columns up with zeros to a multiple of eight, d here is that number: every loop over the columns runs on whole vectors of 32 bytes, as in the code of the row method (grit). */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#ifdef SINGLE
typedef float R;
#else
typedef double R;
#endif
typedef struct {
    int64_t alg, n, d, K, B, plain, kind, left, pos, grads, chunk;
    const R *X, *Xp; const double *x2; const int32_t *y; const R *M, *u; R *W, *J, *tab, *A, *aux, *big; const double *rowp, *rows; int32_t *seen; int64_t *perm, *order; const double *keep; const int64_t *other; R *save;
    double lam, a, T, wa, snap, tol, par[8]; uint64_t s[4], coin[4];
} run_t;
#define FOR(c, m) for (int64_t c = 0; c < (m); c++)
#define PRAGMA(x) _Pragma(#x)
#define EACH FOR(k, K)
/* exp of K numbers <= 0 (or any in [-700, 700]), four at a time: r = z - m log 2, Taylor polynomial of degree 12 on |r| <= log(2)/2 (relative error 5e-16), times 2^m */
typedef double v4 __attribute__((vector_size(32))); typedef int64_t i4 __attribute__((vector_size(32)));
static inline v4 exp4(v4 z) {
    const v4 lo = {-708, -708, -708, -708}, hi = {709, 709, 709, 709}, magic = {0x1.8p52, 0x1.8p52, 0x1.8p52, 0x1.8p52}; z = (v4)(((i4)z & (z > lo)) | ((i4)lo & ~(z > lo))); z = (v4)(((i4)z & (z < hi)) | ((i4)hi & ~(z < hi)));
    const v4 t = z * 0x1.71547652b82fep0 + magic, m = t - magic, r = (z - m * 0x1.62e42fefa39efp-1) - m * 0x1.abc9e3b39803fp-56;
    const v4 r2 = r * r, r4 = r2 * r2, high = (r * (1.0 / 39916800) + 1.0 / 3628800) * r2 + (r * (1.0 / 362880) + 1.0 / 40320) + r4 * (1.0 / 479001600);      /* by pairs: a shorter chain than Horner's */
    const v4 p = (high * r4 + ((r * (1.0 / 5040) + 1.0 / 720) * r2 + (r * (1.0 / 120) + 1.0 / 24))) * r4 + ((r * (1.0 / 6) + 0.5) * r2 + (r + 1.0));
    return (v4)((i4)p + (((i4)t) << 52));
}
/* p <- softmax(z), returns log sum exp(z) */
static double softmax(int64_t K, const double *z, double *p) {
    double mx = z[0], sm = 0; v4 v; for (int64_t k = 1; k < K; k++) if (z[k] > mx) mx = z[k];
    for (int64_t k = 0; k < K; k += 4) { const int64_t m = K - k < 4 ? K - k : 4; v = (v4){-708, -708, -708, -708}; FOR(j, m) v[j] = z[k + j] - mx; v = exp4(v); FOR(j, m) { p[k + j] = v[j]; sm += v[j]; } }
    const double q = 1 / sm; EACH p[k] *= q;
    return mx + log(sm);
}
/* the row equations are solved in the precision of the tables: vectors of eight floats or four doubles, arrays filled up to a multiple of LANES */
typedef R vr __attribute__((vector_size(32)));
enum { LANES = 32 / sizeof(R) };
#ifdef SINGLE
typedef int32_t ir __attribute__((vector_size(32)));
static inline vr expr(vr z) {                                            /* the same scheme in single precision, the polynomial of gritk.c (degree 5): relative error 2e-7 */
    const vr lo = (vr){} - 80.0f; const ir in = z > lo; z = (vr)(((ir)z & in) | ((ir)lo & ~in));
    const vr t = z * 0x1.715476p+0f + 0x1.8p23f, m = t - 0x1.8p23f, r = (z - m * 0x1.62e4p-1f) - m * 0x1.7f7d1cp-20f;
    const vr r2 = r * r, p = ((r * 0.008312501013278961f + 0.041890330612659454f) * r2 + (r * 0.16667115688323975f + 0.499992311000824f)) * r2 + (r + 1.0f);
    return (vr)(((ir)p + (((ir)t) << 23)) & in);                         /* zero below exp(-80), and in the filling of the arrays */
}
static inline vr top2(vr a, vr b) { const ir c = a > b; return (vr)(((ir)a & c) | ((ir)b & ~c)); }
static inline R top1(vr a) { a = top2(a, __builtin_shuffle(a, (ir){4, 5, 6, 7, 0, 1, 2, 3})); a = top2(a, __builtin_shuffle(a, (ir){2, 3, 0, 1, 6, 7, 4, 5})); return a[0] > a[1] ? a[0] : a[1]; }
static inline R add(vr v) { __m128 q = _mm_add_ps(_mm256_castps256_ps128((__m256)v), _mm256_extractf128_ps((__m256)v, 1)); q = _mm_add_ps(q, _mm_movehl_ps(q, q)); return _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1))); }
static inline vr lanes(const vr *h) {                                    /* the sums of the lanes of eight vectors, in one vector */
#define PAIRS(a, b) _mm256_hadd_ps((__m256)(a), (__m256)(b))
    const __m256 p = PAIRS(PAIRS(h[0], h[1]), PAIRS(h[2], h[3])), q = PAIRS(PAIRS(h[4], h[5]), PAIRS(h[6], h[7]));
    return (vr)_mm256_permute2f128_ps(p, q, 0x20) + (vr)_mm256_permute2f128_ps(p, q, 0x31);
}
#else
static inline vr expr(vr z) { return (vr)((i4)exp4(z) & (z > (vr){} - 600.0)); }      /* zero below exp(-600), and in the filling of the arrays */
static inline vr top2(vr a, vr b) { const i4 c = a > b; return (vr)(((i4)a & c) | ((i4)b & ~c)); }
static inline R top1(vr a) { a = top2(a, __builtin_shuffle(a, (i4){2, 3, 0, 1})); return a[0] > a[1] ? a[0] : a[1]; }
static inline R add(vr v) { const __m128d q = _mm_add_pd(_mm256_castpd256_pd128((__m256d)v), _mm256_extractf128_pd((__m256d)v, 1)); return _mm_cvtsd_f64(_mm_add_sd(q, _mm_unpackhi_pd(q, q))); }
static inline vr lanes(const vr *h) {                                    /* the sums of the lanes of four vectors, in one vector */
    const __m256d p = _mm256_hadd_pd((__m256d)h[0], (__m256d)h[1]), q = _mm256_hadd_pd((__m256d)h[2], (__m256d)h[3]);
    return (vr)_mm256_permute2f128_pd(p, q, 0x20) + (vr)_mm256_permute2f128_pd(p, q, 0x31);
}
#endif
/* the same vectors at any address; N = d / LANES of them in a row. SUM: h = sum over the columns of an expression in c, four partial sums (SUMV: the lanes not added yet); SUM2: two sums, A and B, in one loop */
typedef R vu __attribute__((vector_size(32), aligned(sizeof(R)), may_alias));
#define INL static inline __attribute__((always_inline))
#define SUMV(h, c, ...) vr h; { vr a_ = {}, b_ = {}, c_ = {}, d_ = {}; int64_t o_ = 0; \
    for (; o_ + 4 <= N; o_ += 4) { { const int64_t c = o_; a_ += __VA_ARGS__; } { const int64_t c = o_ + 1; b_ += __VA_ARGS__; } { const int64_t c = o_ + 2; c_ += __VA_ARGS__; } { const int64_t c = o_ + 3; d_ += __VA_ARGS__; } } \
    for (; o_ < N; o_++) { const int64_t c = o_; a_ += __VA_ARGS__; } h = (a_ + b_) + (c_ + d_); }
#define SUM(h, c, ...) SUMV(h##_v, c, __VA_ARGS__) const R h = add(h##_v);
#define SUM2(h, e, c, ...) R h, e; { vr a_ = {}, b_ = {}, c_ = {}, d_ = {}; int64_t o_ = 0; \
    for (; o_ + 2 <= N; o_ += 2) { { const int64_t c = o_; vr A = a_, B = b_; __VA_ARGS__ a_ = A; b_ = B; } { const int64_t c = o_ + 1; vr A = c_, B = d_; __VA_ARGS__ c_ = A; d_ = B; } } \
    if (o_ < N) { const int64_t c = o_; vr A = a_, B = b_; __VA_ARGS__ a_ = A; b_ = B; } h = add(a_ + c_); e = add(b_ + d_); }


/* THE NUMBERS OF A ROW, one per class, stand in m = ceil(K / LANES) vectors from three classes on (extra lanes: margins -1e30, the rest 0), in the lane 0 of one vector for two classes. hot: the vectors of e_lab. */
#define SIZE(K) (((K) + LANES - 1) / LANES)
#define STRIDE(K) ((K) == 1 ? 1 : ((K) + 7) / 8 * 8)                     /* numbers of a row in the tables */
INL void gather(int64_t K, int64_t m, const vr *H, const vr *fill, vr *V) { if (K == 1) V[0] = (vr){add(H[0])}; else FOR(j, m) V[j] = lanes(H + j * LANES) + fill[j]; }
INL void take(int64_t K, int64_t m, const R *ti, vr *T) { if (K == 1) T[0] = (vr){ti[0]}; else FOR(j, m) T[j] = ((const vu *)ti)[j]; }
INL void put(int64_t K, int64_t m, const vr *T, R *ti) { if (K == 1) ti[0] = T[0][0]; else FOR(j, m) ((vu *)ti)[j] = T[j]; }
/* Proximal step of the loss of one row, written on its residual: q with q = p(v - s q) - e_lab; q on input: start. tol: bound of the error left, from the terms that the last step neglects.
   Two classes: steps of third order (Chebyshev) kept inside a bracket, bisection when a step leaves it or does not halve the last but one. f' = 1 + 2 s p (1 - p), f'' = -4 s^2 p (1 - p)(1 - 2 p); error of a step dx with
   2 s |dx| <= 1: about |dx| (2 t^2 + (2/3) (s dx)^2 (1 - 1/f')), t = f f'' / (2 f'^2) */
static double solve1(double v, double s, int lab, double x, double tol) {
    double lo = -lab, hi = 1 - lab, dxo = 1, dx = 1; x = fmin(fmax(x, lo), hi);
    for (int it = 0; it < 200; it++) {
        const double p = 1 / (1 + exp(-2 * (v - s * x))), pq = p * (1 - p), f = x - (p - lab), i1 = 1 / (1 + 2 * s * pq), n1 = f * i1, t = -2 * s * s * pq * (1 - 2 * p) * n1 * i1, st = n1 * (1 + t), xn = x - st;
        if (f == 0) break;
        if (f > 0) hi = x; else lo = x;
        if (!(xn > lo && xn < hi) || fabs(2 * st) > fabs(dxo)) { dxo = dx; dx = 0.5 * (hi - lo); x = lo + dx; if (dx < 1e-15) break; continue; }
        dxo = dx; dx = fabs(st); x = xn; if (2 * s * dx <= 1 && dx * (2 * t * t + 0.7 * s * s * dx * dx * (1 - i1)) <= tol) break;
    }
    return x;
}
/* Three classes or more: Newton on g(q) = q - p(v - s q) + e_lab, the gradient of phi(q) = [log sum exp(v - s q) + s |q|^2 / 2 + s q_lab] / s. A step is accepted when |g| is halved (at most twelve times on this ground: no
   cycle), else when phi does not grow, else halved: the logarithms are needed in the second case only. The last step is taken without looking again: after a step S with s |S| <= 1 (p moves by a small factor), |g| is
   about s^2 / 2 times the variance of S under p, and the error on q at most |g|. */
static void solveK(int64_t m, const vr *V0, double s, int lab, const vu *restrict hot, vr *restrict Q, double tol) {
    vr V[m], P[m], G[m], N[m], S[m], I[m]; const R s1 = s, end = tol, near = 1 / (s * s); R old = INFINITY, step = 1, wm = 0, ws = 1, wl = 0; int free = 12; const int calm = s < (sizeof(R) == 4 ? 16 : 120);      /* calm: no overflow, one shift serves all the rounds */
    vr big = V0[0]; for (int64_t j = 1; j < m; j++) big = top2(V0[j], big);
    const R top = top1(big); FOR(j, m) { V[j] = V0[j] - top; N[j] = Q[j]; S[j] = (vr){}; }
    for (int it = 0; it < 200; it++) {
        R mx = 0; vr sum = {}, g0 = {}, a = {}, b = {}, e0 = {}, e1 = {}, e2 = {}; FOR(j, m) P[j] = V[j] - s1 * N[j];
        if (!calm) { big = P[0]; for (int64_t j = 1; j < m; j++) big = top2(P[j], big); mx = top1(big); FOR(j, m) P[j] -= mx; }
        const R zl = ((R *)P)[lab]; FOR(j, m) { P[j] = expr(P[j]); sum += P[j]; }
        const R sm = add(sum), w = 1 / sm; FOR(j, m) { G[j] = N[j] - P[j] * w + hot[j]; I[j] = 1 / (sm + s1 * P[j]); g0 += G[j] * G[j]; }
        const R g2 = add(g0);
        if (4 * g2 <= old && free > 0) free--;
        else if (g2 > 64 * tol * tol) {
            R q0 = 0, q1 = 0; FOR(j, m) { q0 += add(Q[j] * Q[j]); q1 += add(N[j] * N[j]); }
#define PHI(mx, sm, zl, q2) ((double)(mx) + log((double)(sm)) - ((double)(mx) + (zl)) + 0.5 * s * (q2))
            const double before = PHI(wm, ws, wl, q0);
            if (PHI(mx, sm, zl, q1) > before + (sizeof(R) == 4 ? 1e-6 : 1e-13) * fabs(before) && step > 1e-6f) { step *= 0.5f; FOR(j, m) N[j] = Q[j] - step * S[j]; continue; }
        }
        old = g2; step = 1; wm = mx; ws = sm; wl = zl;
        FOR(j, m) { const vr D = P[j] * I[j]; a += D * G[j]; b += D; Q[j] = N[j]; }
        const R h = s1 * w * add(a) / add(b); FOR(j, m) { const vr t = (G[j] + P[j] * h) * (sm * I[j]), pt = P[j] * t; S[j] = t; N[j] = Q[j] - t; e0 += t * t; e1 += pt; e2 += pt * t; }
        const R mean = w * add(e1), far = add(e0); if (!(far > near) && !(s1 * s1 * (w * add(e2) - mean * mean) > end)) break; if (far != far) break;
    }
    FOR(j, m) Q[j] = N[j];
}
/* the new residual of the row whose old one is T: margins V at the point before, step s */
INL void solve(int64_t K, int64_t m, const vr *V, double s, int lab, const vu *hot, vr *Q, double tol) { if (K == 1) Q[0] = (vr){solve1(V[0][0], s, lab, Q[0][0], tol)}; else solveK(m, V, s, lab, hot, Q, tol); }
/* residual p(v) - e_lab of one row, in the precision of the tables from three classes on */
INL void resid(int64_t K, int64_t m, const vr *V, int lab, const vu *hot, vr *Q) {
    if (K == 1) { Q[0] = (vr){1 / (1 + exp(-2 * (double)V[0][0])) - lab}; return; }
    vr big = V[0], sum = {}; for (int64_t j = 1; j < m; j++) big = top2(V[j], big);
    const R top = top1(big); FOR(j, m) { Q[j] = expr(V[j] - top); sum += Q[j]; } const R w = 1 / add(sum); FOR(j, m) Q[j] = Q[j] * w - hot[j];
}
/* loss of one row as a function of its margins, with gradient resid() (K = 1: half of the two-class loss) */
static double loss(int64_t K, const double *v, int lab) {
    if (K == 1) { const double z = lab ? -2 * v[0] : 2 * v[0]; return 0.5 * (z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))); }
    double p[K]; return softmax(K, v, p) - v[lab];
}
/* margins W x, one vector per class whose lanes are to be added (gather) */
INL void margins(int64_t K, int64_t N, const R *W, const vu *restrict x, vr *H) { EACH { const vu *restrict w = (const vu *)W + k * N; SUMV(h, c, w[c] * x[c]) H[k] = h; } }
/* the constants of a proximal step g in the metric, kept as long as g stays: C[0..N): 1/(1 + g lam M), C[N..2N): u M / (1 + g lam M), Q: u . the latter */
typedef struct { vr *C; double Q, g; } cache_t;
static void constants(const run_t *z, cache_t *ca, double g) {
    const int64_t N = z->d / LANES; const vu *M = (const vu *)z->M, *u = (const vu *)z->u; vr *restrict sh = ca->C, *restrict V = ca->C + N; const R gl = g * z->lam;
    SUM(Q, c, ({ sh[c] = 1 / (1 + gl * M[c]); V[c] = u[c] * M[c] * sh[c]; V[c] * u[c]; })) ca->Q = Q; ca->g = g;
}
/* ONE SWEEP OVER THE ITERATE:  W <- argmin_Y (lam/2) sum_c M_c Y_c^2 + |Y - (W - f b' - g fd G P)|^2_{P^-1} / (2 g),  P = I - a u u'  (plain: (W - f b' - g fd G) / (1 + g lam)), i.e. a gradient step along the row b = x'P
   (weights f, one per class) and along the mean gradient G (weight fd), then the exact proximal step of the ridge. In the same loops, when asked: the margins H = W x at the new W (as `margins`), and G <- G + up x' after its use.
   f, G, H, up: NULL when absent (known at compile time: each caller gets its own loops). */
INL void sweep(const run_t *z, cache_t *ca, R *W_, R *G_, double g, double fd, const R *f, const vu *restrict b, const vu *restrict x, vr *H, const R *up) {
    const int64_t K = z->K, N = z->d / LANES; const double lam = z->lam, a = z->a;
#define ROWS vu *restrict w = (vu *)W_ + k * N, *restrict j = (vu *)G_ + k * N; const R fk = f ? f[k] : 0, uk = up ? up[k] : 0; (void)j; (void)fk; (void)uk;
#define MOVED ({ vr t_ = w[c]; if (G_) t_ -= gf * j[c]; if (f) t_ -= fk * b[c]; t_; })
#define NEXT(value) ({ const vr y_ = value; w[c] = y_; if (up) j[c] += uk * x[c]; y_; })
    const R gf = g * fd;
    if (z->plain) { const R q = 1 / (1 + g * lam); EACH { ROWS if (H) { SUMV(h, c, NEXT(q * MOVED) * x[c]) H[k] = h; } else FOR(c, N) (void)NEXT(q * MOVED); } return; }
    if (g != ca->g) constants(z, ca, g);
    const vr *restrict sh = ca->C, *restrict V = ca->C + N; const vu *restrict u = (const vu *)z->u;
    if (a == 0) { EACH { ROWS if (H) { SUMV(h, c, NEXT(MOVED * sh[c]) * x[c]) H[k] = h; } else FOR(c, N) (void)NEXT(MOVED * sh[c]); } return; }      /* a diagonal metric */
    const double Q = ca->Q;
    EACH {
        ROWS SUM2(uj0, h0, c, { const vr t = MOVED; w[c] = t; if (G_) A += u[c] * j[c]; B += V[c] * t; })
        const double uj = uj0 * fd, h1 = (h0 + g * Q * a * uj) / (1 - g * lam * Q * a); const R q = g * a * (uj + lam * h1);
        if (H) { SUMV(h, c, NEXT((w[c] + q * u[c]) * sh[c]) * x[c]) H[k] = h; } else FOR(c, N) (void)NEXT((w[c] + q * u[c]) * sh[c]);
    }
}
/* metric case: bz <- the row x'P after the proximal step of the ridge with step g; returns its product with x (plain case: bz = x / (1 + g lam), done in place by the callers) */
INL double shrunk(const run_t *z, cache_t *ca, const vu *restrict x, const vu *restrict xp, double g, vr *restrict bz) {
    const int64_t N = z->d / LANES; const double lam = z->lam, a = z->a; if (g != ca->g) constants(z, ca, g);
    const vr *restrict sh = ca->C, *restrict V = ca->C + N; const vu *restrict u = (const vu *)z->u;
    if (a == 0) { SUM(h, c, ({ const vr t = x[c] * sh[c]; bz[c] = t; t * x[c]; })) return h; }
    SUM(h0, c, V[c] * xp[c]) const R q = g * a * lam * h0 / (1 - g * lam * ca->Q * a); SUM(h, c, ({ const vr t = (xp[c] + q * u[c]) * sh[c]; bz[c] = t; t * x[c]; })) return h;
}
static inline void ask(const R *x, int64_t d) { const int64_t m = d * sizeof(R) < 2048 ? d * sizeof(R) : 2048; for (int64_t c = 0; c < m; c += 64) __builtin_prefetch((const char *)x + c); }
/* cnt visits, rows order[0..cnt). alg: 1 SAGA / inner step of loopless SVRG, 2 BS-Point-SAGA, 3 SAG, 4 loopless Katyusha, 5 Point-SAGA, 6 SPDHG (Algorithms 1 and 3), 7 SDCA, 8 implicit SGD.
   W: iterate (K x d), J: mean of the table gradients (1/n) sum_i tab_i x_i', tab (n x K): residual kept for each row, A: running average of the iterates (weight max(3/(t+3), wa); wa < 0: none), T: visits so far.
   rowp[i] = 1/(n p_i) (1: uniform draws), rows[i]: own proximal step of the row in margin units (SPDHG: 1/(n sigma_i)); aux, big: see each method; par: constants, some updated. */
static void visits(run_t *z, const int64_t *order, int64_t cnt) {
    const int64_t n = z->n, d = z->d, K = z->K, N = d / LANES, m = SIZE(K), Kt = STRIDE(K); const int plain = z->plain; const double lam = z->lam, a = z->a, tol = z->tol, dec = exp(-log(2.0) / n);
    const R *X = z->X, *Xp = z->Xp; R *W = z->W, *J = z->J, *aux = z->aux; const vu *M = (const vu *)z->M, *u = (const vu *)z->u; double *par = z->par;
    vr V[m], T[m], Q[m], D[m], F[m], U[m], H[m * LANES], fill[m], one[2 * m], C[2 * N], bz[N], E[K * N]; memset(H, 0, sizeof H); memset(fill, 0, sizeof fill); memset(one, 0, sizeof one); cache_t ca = {C, 0, -1};
    const R *f = (R *)F, *up = (R *)U, *dl = (R *)D, *r = (R *)Q; ((R *)one)[m * LANES] = 1; for (int64_t k = K; k < m * LANES; k++) ((R *)fill)[k] = -1e30f;
    FOR(t, cnt) {
        const int64_t i = order[t]; const vu *restrict x = (const vu *)(X + i * d), *restrict xp = (const vu *)(Xp + i * d); R *restrict ti = z->tab + i * Kt; const int lab = z->y[i]; const vu *restrict hot = (const vu *)((R *)one + m * LANES - lab);
        if (t + 2 < cnt) { const int64_t q = order[t + 2]; ask(X + q * d, d); if (Xp != X) ask(Xp + q * d, d); __builtin_prefetch(z->tab + q * Kt); }
        take(K, m, ti, T);
        switch (z->alg) {
        case 1: {   /* SAGA, Defazio, Bach, Lacoste-Julien 2014, eq. (1): w <- prox_h^g( w - g [ f_j'(w) - f_j'(phi_j) + (1/n) sum_i f_i'(phi_i) ] ), h = ridge; with draws of probability p_j the difference is
                       divided by n p_j (Schmidt et al. 2015, Section 5.1). par[7] = 0: the table is not written (loopless SVRG, Kovalev et al. 2020, Algorithm 1: the table holds the reference point) */
            const double g = par[0]; const R fg = g * z->rowp[i], f2 = 1.0 / n; const int tab = par[7] != 0;
            margins(K, N, W, x, H); gather(K, m, H, fill, V); resid(K, m, V, lab, hot, Q);
            FOR(j, m) { D[j] = Q[j] - T[j]; F[j] = fg * D[j]; U[j] = f2 * D[j]; } if (tab) put(K, m, Q, ti);
            if (tab) sweep(z, &ca, W, J, g, 1, f, xp, x, NULL, up); else sweep(z, &ca, W, J, g, 1, f, xp, x, NULL, NULL);
        } break;
        case 2: {   /* BS-Point-SAGA, Zhou, So, Cheng 2020, Algorithm 3. Its shifted gradients grad f_i(phi_i) - mu phi_i are here the loss parts r_i x_i' (f_i = loss_i + ridge), so the table of points is not needed:
                       z = x + g (r_i x_i' - J),  x+ = prox of loss_i + ridge at z, i.e.  x <- prox_ridge(x - g J), then x+ = x - g (r_i+ - r_i) prox_ridge(x_i)'. */
            const double g = par[0], q = 1 / (1 + g * lam);
            sweep(z, &ca, W, J, g, 1, NULL, NULL, x, H, NULL); const double s = g * (plain ? q * z->x2[i] : shrunk(z, &ca, x, xp, g, bz));
            gather(K, m, H, fill, V); FOR(j, m) { V[j] += (R)s * T[j]; Q[j] = T[j]; }
            solve(K, m, V, s, lab, hot, Q, tol); FOR(j, m) D[j] = Q[j] - T[j]; put(K, m, Q, ti);
            const vu *restrict b = plain ? x : (const vu *)bz; const R fg = plain ? g * q : g, f2 = 1.0 / n;
            EACH { const R fk = fg * dl[k], uk = f2 * dl[k]; vu *restrict w = (vu *)W + k * N, *restrict j = (vu *)J + k * N; FOR(c, N) { w[c] -= fk * b[c]; j[c] += uk * x[c]; } }
        } break;
        case 3: {   /* SAG, Schmidt, Le Roux, Bach 2017, Algorithm 2: d <- d - y_i + f_i'(x), y_i <- f_i'(x), x <- (1 - alpha lam) x - (alpha/m) d, m = rows seen so far (the ridge by its exact proximal step here);
                       par[1] > 0: line search of Section 4.6: L <- L 2^(-1/n), doubled while f_i(x - f_i'(x)/L) > f_i(x) - |f_i'(x)|^2/(2L) (test only if |f_i'|^2 > 1e-8), alpha = par[0] / (L + ridge).
                       The change of d by the row is taken out of the step along d: the sweep is that of SAGA with another weight */
            margins(K, N, W, x, H); gather(K, m, H, fill, V); resid(K, m, V, lab, hot, Q);
            if (!z->seen[i]) { z->seen[i] = 1; par[2] += 1; }
            double al = par[0];
            if (par[1] != 0) {
                double L = (par[1] < 0 ? 0.5 * z->x2[i] : par[1]) * dec, g2 = 0, vd[K], vt[K]; EACH { vd[k] = ((R *)V)[k]; g2 += (double)r[k] * r[k]; }      /* first estimate: the bound of the first row drawn */
                g2 *= z->x2[i];
                if (g2 * (K == 1 ? 2 : 1) > 1e-8) { const double f0 = loss(K, vd, lab); for (int it = 0; it < 60; it++) { EACH vt[k] = vd[k] - z->x2[i] / L * r[k]; if (loss(K, vt, lab) <= f0 - g2 / (2 * L)) break; L *= 2; } }
                par[1] = L; al = par[0] / (L + par[3]);
            }
            const double fd = n / par[2]; const R fg = al * fd / n, f2 = 1.0 / n;
            FOR(j, m) { D[j] = Q[j] - T[j]; F[j] = fg * D[j]; U[j] = f2 * D[j]; } put(K, m, Q, ti);
            sweep(z, &ca, W, J, al, fd, f, xp, x, NULL, up);
        } break;
        case 4: {   /* loopless Katyusha, Kovalev, Horvath, Richtarik 2020, Algorithm 2. W = y^k, aux = z^k, aux + K d = w^k (reference point; tab and J hold its gradients).
                       x = th1 z + th2 w + (1 - th1 - th2) y;  g = f_i'(x) - f_i'(w) + f'(w);  z+ = (eta sg x + z - (eta/L) g) / (1 + eta sg);  y+ = x + th1 (z+ - z);  eta = th2 / ((1 + th2) th1).  Ridge inside f. */
            const double th1 = par[1], th2 = par[2], eta = th2 / ((1 + th2) * th1); const R t1 = th1, t2 = th2, t3 = 1 - th1 - th2, e1 = eta / par[0], e2 = 1 / (1 + eta * par[3]), e3 = eta * par[3], l = lam;
            EACH { vr *restrict e = E + k * N; const vu *restrict zz = (vu *)aux + k * N, *restrict ws = (vu *)aux + (K + k) * N, *restrict w = (vu *)W + k * N; SUMV(h, c, ({ const vr ec = t1 * zz[c] + t2 * ws[c] + t3 * w[c]; e[c] = ec; ec * x[c]; })) H[k] = h; }
            gather(K, m, H, fill, V); resid(K, m, V, lab, hot, Q); FOR(j, m) D[j] = Q[j] - T[j];
            EACH {
                const R dk = dl[k]; const vr *restrict e = E + k * N; const vu *restrict j = (vu *)J + k * N; vu *restrict zz = (vu *)aux + k * N, *restrict w = (vu *)W + k * N;
                if (plain) { FOR(c, N) { const vr gp = dk * x[c] + j[c] + l * e[c], zn = (e3 * e[c] + zz[c] - e1 * gp) * e2; w[c] = e[c] + t1 * (zn - zz[c]); zz[c] = zn; } continue; }
                R ag = 0; if (a != 0) { SUM(gu, c, (j[c] + l * M[c] * e[c]) * u[c]) ag = a * gu; }
                FOR(c, N) { const vr gp = dk * xp[c] + j[c] + l * M[c] * e[c] - ag * u[c], zn = (e3 * e[c] + zz[c] - e1 * gp) * e2; w[c] = e[c] + t1 * (zn - zz[c]); zz[c] = zn; }
            }
        } break;
        case 5: {   /* Point-SAGA, Defazio 2016, Algorithm 1, with the ridge inside every term (its Section 4 and appendix: prox of F_i = f_i + ridge from the prox of f_i):
                       z_j = x + g (g_j - mean g), x+ = prox_j^g(z_j), g_j+ = (z_j - x+)/g = r_j+ x_j + lam x+.  big: the point of the last visit of every row (n K d), aux: their mean. */
            const double g = par[0], q = 1 / (1 + g * lam); const R l = lam; vu *restrict wo = (vu *)(z->big + i * K * d), *restrict mean = (vu *)aux; double s;
            if (t + 2 < cnt) ask(z->big + order[t + 2] * K * d, K * d);
            if (plain) { s = g * q * z->x2[i]; EACH { vu *restrict w = (vu *)W + k * N; const vu *restrict j = (vu *)J + k * N, *restrict b = mean + k * N, *restrict o = wo + k * N; const R q1 = q, f0 = q * g * ((R *)T)[k], f1 = q * g;
                SUMV(h, c, ({ const vr wc = q1 * w[c] + f0 * x[c] - f1 * (j[c] + l * (b[c] - o[c])); w[c] = wc; wc * x[c]; })) H[k] = h; } }
            else {
                EACH { vr *restrict e = E + k * N; const vu *restrict j = (vu *)J + k * N, *restrict b = mean + k * N, *restrict o = wo + k * N; FOR(c, N) e[c] = j[c] + l * M[c] * (b[c] - o[c]); } FOR(j, m) F[j] = (R)-g * T[j];
                sweep(z, &ca, W, (R *)E, g, 1, f, xp, x, H, NULL); s = g * shrunk(z, &ca, x, xp, g, bz);
            }
            gather(K, m, H, fill, V); FOR(j, m) Q[j] = T[j];
            solve(K, m, V, s, lab, hot, Q, tol); FOR(j, m) D[j] = Q[j] - T[j]; put(K, m, Q, ti);
            const vu *restrict p = plain ? x : (const vu *)bz; const R fg = plain ? g * q : g, f3 = 1.0 / n;
            EACH { const R fk = fg * r[k], f2 = f3 * dl[k]; vu *restrict w = (vu *)W + k * N, *restrict j = (vu *)J + k * N, *restrict b = mean + k * N, *restrict o = wo + k * N;
                FOR(c, N) { const vr wc = w[c] - fk * p[c]; w[c] = wc; j[c] += f2 * x[c]; b[c] += (wc - o[c]) * f3; o[c] = wc; } }
        } break;
        case 6: {   /* SPDHG, Chambolle, Ehrhardt, Richtarik, Schonlieb 2018, Algorithm 1 (par[2] <= 0) and Algorithm 3 (DA-SPDHG, par[2] = sigma~_k > 0), serial sampling. With y_i = r_i / n:
                       x+ = prox_{tau g}(x - tau A* ybar);  y_i+ = prox_{sigma_i f_i*}(y_i + sigma_i A_i x+), i.e. r_i+ = p(x+ x_i + s (r_i - r_i+)) - e, s = 1/(n sigma_i);  A* ybar+ = J+ + (theta/(n p_i)) (r_i+ - r_i) x_i'.
                       aux[0..K): theta/(n p_j) (r_j+ - r_j) of the last visit, par[4]: its row (-1: none). Algorithm 3: sigma_i = sigma~/(mu_i [p_i - 2 (1 - p_i) sigma~]) (21), theta = (1 + 2 sigma~)^(-1/2),
                       tau <- tau/theta, sigma~ <- theta sigma~ (line 6); par[3] = mu_i / n. */
            const double tau = par[0], sgt = par[2]; const int64_t last = (int64_t)par[4];
            if (last >= 0) { take(K, m, aux, F); FOR(j, m) F[j] *= (R)tau; sweep(z, &ca, W, J, tau, 1, f, (const vu *)(Xp + last * d), x, H, NULL); } else sweep(z, &ca, W, J, tau, 1, NULL, NULL, x, H, NULL);
            double s = z->rows[i], th = par[1];
            if (sgt > 0) { const double p = 1 / (n * z->rowp[i]); s = par[3] * (p - 2 * (1 - p) * sgt) / sgt; th = 1 / sqrt(1 + 2 * sgt); }
            gather(K, m, H, fill, V); FOR(j, m) { V[j] += (R)s * T[j]; Q[j] = T[j]; }
            solve(K, m, V, s, lab, hot, Q, tol); const R ex = th * z->rowp[i], f2 = 1.0 / n; FOR(j, m) { D[j] = Q[j] - T[j]; F[j] = ex * D[j]; } put(K, m, Q, ti); put(K, m, F, aux);
            EACH { const R uk = f2 * dl[k]; vu *restrict j = (vu *)J + k * N; FOR(c, N) j[c] += uk * x[c]; }
            par[4] = (double)i;
            if (sgt > 0) { par[0] = tau / th; par[2] = th * sgt; }
        } break;
        case 7: {   /* dual coordinate ascent, exact maximisation over the dual block of the row (Shalev-Shwartz and Zhang 2013; softmax: Yu, Huang, Lin 2011): W = -(1/(lam n)) sum_i r_i x_i' is kept,
                       r_i+ = p(W+ x_i) - e with W+ = W - (r_i+ - r_i) x_i'/(lam n). Raw data only (the method does not depend on the metric). */
            const double s = z->x2[i] / (lam * n); const R f1 = 1 / (lam * n);
            margins(K, N, W, x, H); gather(K, m, H, fill, V); FOR(j, m) { V[j] += (R)s * T[j]; Q[j] = T[j]; }
            solve(K, m, V, s, lab, hot, Q, tol); FOR(j, m) D[j] = Q[j] - T[j]; put(K, m, Q, ti);
            EACH { const R fk = f1 * dl[k]; vu *restrict w = (vu *)W + k * N; FOR(c, N) w[c] -= fk * x[c]; }
        } break;
        case 8: {   /* implicit stochastic gradient (no table): W+ = argmin loss_i(Y x_i) + ridge(Y) + |Y - W|^2/(2 g), g = par[0] / (1 + t / par[1]) */
            const double g = par[0] / (1 + z->T / par[1]), q = 1 / (1 + g * lam);
            sweep(z, &ca, W, NULL, g, 0, NULL, NULL, x, H, NULL); gather(K, m, H, fill, V); const double s = g * (plain ? q * z->x2[i] : shrunk(z, &ca, x, xp, g, bz));
            resid(K, m, V, lab, hot, Q); solve(K, m, V, s, lab, hot, Q, tol);
            const vu *restrict p = plain ? x : (const vu *)bz; const R fg = plain ? g * q : g; EACH { const R fk = fg * r[k]; vu *restrict w = (vu *)W + k * N; FOR(c, N) w[c] -= fk * p[c]; }
        } break;
        }
        z->T += 1; if (z->wa < 0) continue;                             /* no average (timed runs that return the last iterate) */
        const R q = fmax(3.0 / (z->T + 3.0), z->wa); vu *restrict A = (vu *)z->A; const vu *restrict w = (vu *)W;
        FOR(c, K * N) A[c] += q * (w[c] - A[c]);
    }
}
/* w <- keep w + sum_{r < b} f[r] x_r, the rows four at a time */
static void add_rows(int64_t N, int64_t b, const R *const *x, const double *f, vu *restrict w) {
    int64_t r = 0;
    for (; r + 4 <= b; r += 4) { const vu *x0 = (const vu *)x[r], *x1 = (const vu *)x[r + 1], *x2 = (const vu *)x[r + 2], *x3 = (const vu *)x[r + 3]; const R f0 = f[r], f1 = f[r + 1], f2 = f[r + 2], f3 = f[r + 3]; FOR(c, N) w[c] += f0 * x0[c] + f1 * x1[c] + f2 * x2[c] + f3 * x3[c]; }
    for (; r < b; r++) { const vu *x0 = (const vu *)x[r]; const R f0 = f[r]; FOR(c, N) w[c] += f0 * x0[c]; }
}
/* The explicit methods with B rows per step, all evaluated at the same point; the estimator is the mean over the rows of the step. alg 1 (SAGA, loopless SVRG), 3 (SAG, fixed step), 4 (loopless Katyusha).
   A table is written as soon as a row is read: a row drawn twice in a block changes it once. */
static void blocks(run_t *z, const int64_t *order, int64_t cnt) {
    const int64_t n = z->n, d = z->d, K = z->K, N = d / LANES, m = SIZE(K), Kt = STRIDE(K), B = z->B, alg = z->alg; const int plain = z->plain, tab = z->par[7] != 0; const double lam = z->lam, a = z->a; R *W = z->W, *J = z->J, *aux = z->aux; double *par = z->par;
    const vu *M = (const vu *)z->M, *u = (const vu *)z->u; vr V[m], T[m], Q[m], H[m * LANES], DL[B * m], fill[m], one[2 * m], C[2 * N], S[N], E[K * N]; double dl[B], f[B]; memset(H, 0, sizeof H); memset(fill, 0, sizeof fill); memset(one, 0, sizeof one);
    ((R *)one)[m * LANES] = 1; for (int64_t k = K; k < m * LANES; k++) ((R *)fill)[k] = -1e30f;
#define STEP(q, k) ((double)((R *)(DL + (q) * m))[k])                     /* new residual minus old one, row q of the block, class k */
    const R *xs[B], *xq[B]; cache_t ca = {C, 0, -1};
    for (int64_t t = 0; t < cnt; t += B) {
        const int64_t b = cnt - t < B ? cnt - t : B; R *at = W;
        for (int64_t q = t + b; q < t + 2 * b && q < cnt; q++) { ask(z->X + order[q] * d, d); if (z->Xp != z->X) ask(z->Xp + order[q] * d, d); }
        if (alg == 4) { const R t1 = par[1], t2 = par[2], t3 = 1 - par[1] - par[2]; const vu *restrict zz = (vu *)aux, *restrict ws = (vu *)aux + K * N, *restrict w = (vu *)W; FOR(c, K * N) E[c] = t1 * zz[c] + t2 * ws[c] + t3 * w[c]; at = (R *)E; }
        FOR(q, b) {
            const int64_t i = order[t + q]; R *ti = z->tab + i * Kt; xs[q] = z->X + i * d; xq[q] = z->Xp + i * d; const int lab = z->y[i];
            take(K, m, ti, T); margins(K, N, at, (const vu *)xs[q], H); gather(K, m, H, fill, V); resid(K, m, V, lab, (const vu *)((R *)one + m * LANES - lab), Q);
            FOR(j, m) DL[q * m + j] = Q[j] - T[j]; if (alg == 3 || (alg == 1 && tab)) put(K, m, Q, ti);
            dl[q] = z->rowp[i]; if (alg == 3 && !z->seen[i]) { z->seen[i] = 1; par[2] += 1; }
        }
        if (alg == 1) {
            const double g = par[0];
            EACH { FOR(q, b) f[q] = -g * dl[q] / b * STEP(q, k); add_rows(N, b, xq, f, (vu *)W + k * N); }
            sweep(z, &ca, W, J, g, 1, NULL, NULL, NULL, NULL, NULL);
            if (tab) EACH { FOR(q, b) f[q] = STEP(q, k) / n; add_rows(N, b, xs, f, (vu *)J + k * N); }
        } else if (alg == 3) {
            EACH { FOR(q, b) f[q] = STEP(q, k) / n; add_rows(N, b, xs, f, (vu *)J + k * N); }
            sweep(z, &ca, W, J, par[0], n / par[2], NULL, NULL, NULL, NULL, NULL);
        } else {
            const double th1 = par[1], th2 = par[2], eta = th2 / ((1 + th2) * th1); const R t1 = th1, e1 = eta / par[0], e2 = 1 / (1 + eta * par[3]), e3 = eta * par[3], l = lam;
            EACH {
                const vr *restrict e = E + k * N; const vu *restrict j = (vu *)J + k * N; vu *restrict zz = (vu *)aux + k * N, *restrict w = (vu *)W + k * N;
                if (plain) FOR(c, N) S[c] = j[c] + l * e[c];
                else if (a == 0) FOR(c, N) S[c] = j[c] + l * M[c] * e[c];
                else { SUM(gu, c, ({ const vr t0 = j[c] + l * M[c] * e[c]; S[c] = t0; t0 * u[c]; })) const R ag = a * gu; FOR(c, N) S[c] -= ag * u[c]; }
                FOR(q, b) f[q] = STEP(q, k) / b;
                add_rows(N, b, xq, f, (vu *)S);
                FOR(c, N) { const vr zn = (e3 * e[c] + zz[c] - e1 * S[c]) * e2; w[c] = e[c] + t1 * (zn - zz[c]); zz[c] = zn; }
            }
        }
        double stay = 1; FOR(q, b) { z->T += 1; stay *= 1 - fmax(3.0 / (z->T + 3.0), z->wa); }
        if (z->wa < 0) continue;
        const R q = 1 - stay; vu *restrict A = (vu *)z->A; const vu *restrict w = (vu *)W; FOR(c, K * N) A[c] += q * (w[c] - A[c]);
    }
}
/* residuals of all the rows at V (into tab) and their mean gradient (into J): n gradients; sums of 256 rows in R, their sum in double */
static void full(run_t *z, const R *at) {
    const int64_t n = z->n, d = z->d, K = z->K, N = d / LANES, m = SIZE(K), Kt = STRIDE(K); vr V[m], Q[m], H[m * LANES], fill[m], one[2 * m]; const R *r = (R *)Q; memset(H, 0, sizeof H); memset(fill, 0, sizeof fill); memset(one, 0, sizeof one);
    ((R *)one)[m * LANES] = 1; for (int64_t k = K; k < m * LANES; k++) ((R *)fill)[k] = -1e30f;
    double S[K * d]; memset(S, 0, sizeof S); memset(z->J, 0, K * d * sizeof(R));
    FOR(i, n) {
        const vu *restrict x = (const vu *)(z->X + i * d); margins(K, N, at, x, H); gather(K, m, H, fill, V); resid(K, m, V, z->y[i], (const vu *)((R *)one + m * LANES - z->y[i]), Q); put(K, m, Q, z->tab + i * Kt);
        EACH { const R f = r[k]; vu *restrict j = (vu *)z->J + k * N; FOR(c, N) j[c] += f * x[c]; }
        if (i % 256 == 255 || i == n - 1) FOR(c, K * d) { S[c] += z->J[c]; z->J[c] = 0; }
    }
    FOR(c, K * d) z->J[c] = S[c] / n;
}
/* ------------------------------------------------------------------ order of the visits: xoshiro256++ (Blackman and Vigna), seeded by rows.py */
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next(uint64_t *s) {
    const uint64_t o = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return o;
}
static inline int64_t below(uint64_t *s, int64_t n) { return (int64_t)(((unsigned __int128)next(s) * (uint64_t)n) >> 64); }
/* order[0..k): kind 0 uniform draws, 1 one fresh permutation of the n rows after the other (perm: the current one, pos: how much of it is used), 2 draws from the law whose alias table is (keep, other) (Walker 1977) */
void draw(run_t *z, int64_t k) {
    const int64_t n = z->n; int64_t *out = z->order, *perm = z->perm; uint64_t *s = z->s;
    if (z->kind == 0) FOR(t, k) out[t] = below(s, n);
    else if (z->kind == 2) FOR(t, k) { const int64_t i = below(s, n); out[t] = (next(s) >> 11) * 0x1p-53 < z->keep[i] ? i : z->other[i]; }
    else for (int64_t t = 0; t < k;) {
        if (z->pos >= n) { for (int64_t i = n - 1; i > 0; i--) { const int64_t j = below(s, i + 1), h = perm[i]; perm[i] = perm[j]; perm[j] = h; } z->pos = 0; }
        const int64_t m = n - z->pos < k - t ? n - z->pos : k - t; memcpy(out + t, perm + z->pos, m * sizeof(int64_t)); z->pos += m; t += m;
    }
}
/* alias table of the law p (sum 1) */
void alias(int64_t n, const double *p, double *keep, int64_t *other, int64_t *work) {
    int64_t lo = 0, hi = n;                                             /* work[0..lo): the light ones, work[hi..n): the heavy ones */
    FOR(i, n) { keep[i] = n * p[i]; other[i] = i; if (keep[i] < 1) work[lo++] = i; else work[--hi] = i; }
    while (lo > 0 && hi < n) { const int64_t l = work[--lo], h = work[hi]; other[l] = h; keep[h] -= 1 - keep[l]; if (keep[h] < 1) { hi++; work[lo++] = h; } }
    while (lo > 0) keep[work[--lo]] = 1;
    while (hi < n) keep[work[hi++]] = 1;
}
/* numbers below the normal range count as zero during the loops (they cost a hundred cycles each and change nothing) */
#define QUIET const unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040);
#define LOUD _mm_setcsr(csr);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
/* Visits until the gradients computed (grads) reach until[0], until[1], ...: clock[m] = time at that moment (same clock as time.perf_counter of Python). snap > 0 (loopless methods): before a step, with probability snap,
   the reference takes the point (x^k, or y^k for Katyusha); the step itself still uses the old reference, so the full gradient at the saved point is computed after it: n more gradients. */
void go(run_t *z, const int64_t *until, int64_t count, double *clock) {
    const int64_t B = z->B, m = z->K * z->d; QUIET
    FOR(q, count) {
        while (z->grads < until[q]) {
            int64_t k = (until[q] - z->grads + B - 1) / B * B; int fresh = 0; if (k > z->chunk) k = z->chunk;
            if (z->snap > 0) { if (z->left > 1) { if (k > (z->left - 1) * B) k = (z->left - 1) * B; z->left -= k / B; } else { k = B; fresh = 1; memcpy(z->save, z->W, m * sizeof(R)); } }
            draw(z, k); if (B > 1) blocks(z, z->order, k); else visits(z, z->order, k);
            z->grads += k;
            if (!fresh) continue;
            full(z, z->save); z->grads += z->n; if (z->alg == 4) memcpy(z->aux + m, z->save, m * sizeof(R));
            z->left = z->snap >= 1 ? 1 : 1 + (int64_t)floor(log1p(-0x1p-53 * (next(z->coin) >> 11)) / log1p(-z->snap));
        }
        clock[q] = now();
    }
    LOUD
}
void start(run_t *z) { full(z, z->W); if (z->alg == 4) FOR(c, 2 * z->K * z->d) z->aux[c] = z->W[c % (z->K * z->d)]; z->left = z->snap >= 1 ? 1 : 1 + (int64_t)floor(log1p(-0x1p-53 * (next(z->coin) >> 11)) / log1p(-z->snap)); }
/* sums over the rows of the losses at two iterates (last iterate and average), from their margins Z (n x 2 K), always in double: S[0], S[1]. K = 1: two classes, margins of the row w kept (W = (-w, w)) */
void losses(int64_t n, int64_t K, const double *Z, const int32_t *y, double *S) {
    double p[K]; S[0] = S[1] = 0;
    FOR(i, n) FOR(m, 2) {
        const double *v = Z + (2 * i + m) * K; const int lab = y[i];
        if (K == 1) { const double z = lab ? -2 * v[0] : 2 * v[0]; S[m] += z > 0 ? z + log1p(exp(-z)) : log1p(exp(z)); } else S[m] += softmax(K, v, p) - v[lab];
    }
}
/* ------------------------------------------------------------------ the data in the coordinates of the method (rows.py, view): rows X0 of d doubles -> X with w columns (filled up with zeros), in the precision of the build */
/* metric 0: X (NULL: the rows are taken as they are) and the squared norms x2 */
void copy_rows(int64_t n, int64_t d, int64_t w, const double *restrict X0, R *restrict X, double *restrict x2) {
    FOR(i, n) {
        const double *restrict o = X0 + i * d; double s = 0;
        if (X) { R *restrict x = X + i * w; R t = 0; _Pragma("omp simd reduction(+ : t)") FOR(c, d) { const R q = o[c]; x[c] = q; t += q * q; } for (int64_t c = d; c < w; c++) x[c] = 0; s = t; }
        else { _Pragma("omp simd reduction(+ : s)") FOR(c, d) s += o[c] * o[c]; }
        x2[i] = s;
    }
}
/* sums over the rows of the columns and of their squares, four rows at a time */
void moments(int64_t n, int64_t d, const double *restrict X0, double *restrict sum, double *restrict square) {
    int64_t i = 0; FOR(c, d) sum[c] = square[c] = 0;
    for (; i + 4 <= n; i += 4) { const double *a = X0 + i * d, *b = a + d, *e = b + d, *f = e + d; _Pragma("omp simd") FOR(c, d) { sum[c] += a[c] + b[c] + e[c] + f[c]; square[c] += a[c] * a[c] + b[c] * b[c] + e[c] * e[c] + f[c] * f[c]; } }
    for (; i < n; i++) { const double *a = X0 + i * d; FOR(c, d) { sum[c] += a[c]; square[c] += a[c] * a[c]; } }
}
/* metric 1: X = X0 D, Xp = X P = X - a (X u) u' (a = 0: Xp is not written), x2 = x' P x */
void scale_rows(int64_t n, int64_t d, int64_t w, const double *restrict X0, const double *restrict D, const R *restrict u, double a, R *restrict X, R *restrict Xp, double *restrict x2) {
    FOR(i, n) {
        const double *restrict o = X0 + i * d; R *restrict x = X + i * w; R t = 0, h = 0;
        _Pragma("omp simd reduction(+ : t, h)") FOR(c, d) { const R q = o[c] * D[c]; x[c] = q; t += q * q; h += q * u[c]; } for (int64_t c = d; c < w; c++) x[c] = 0;
        x2[i] = t; if (a == 0) continue;
        const R f = a * h; R *restrict p = Xp + i * w; FOR(c, w) p[c] = x[c] - f * u[c]; x2[i] = t - a * (double)h * h;
    }
}
/* the row equation, the softmax alone (tests) */
void row_step(int64_t K, const double *v, double s, int lab, double *q, double tol) {
    const int64_t m = SIZE(K); vr V[m], Q[m], one[2 * m]; memset(one, 0, sizeof one); ((R *)one)[m * LANES] = 1; FOR(k, m * LANES) { ((R *)V)[k] = k < K ? v[k] : -1e30f; ((R *)Q)[k] = k < K ? q[k] : 0; }
    QUIET solve(K, m, V, s, lab, (const vu *)((R *)one + m * LANES - lab), Q, tol); LOUD EACH q[k] = ((R *)Q)[k];
}
double softmax_of(int64_t K, const double *z, double *p) { return softmax(K, z, p); }
