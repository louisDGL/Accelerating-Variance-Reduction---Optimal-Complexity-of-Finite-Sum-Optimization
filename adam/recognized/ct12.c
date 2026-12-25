/* Compiled version of ct_adam12 for dense data (adam/bench/methods/_ct_adam12.py: its docstring is the definition; same names here), one core, AVX2 and FMA.
   The products with the rows, the exponential, the objective, the permutations and the clock are in ct12_loops.c, included below: those of the compiled Adam (cadam.c), copied.

   LAYOUTS. Ke rows of W are kept: 1 for two classes (row of class 1, the other is its opposite), K otherwise; Ke x ldw numbers, ldw = d rounded up to 8.
   Symmetric matrices: rows, lower triangle by blocks of 8 (the diagonal blocks are full); the padding is zero.
   THE TABLE keeps, for a row i, what gives J_i: the probabilities P_i and log-probabilities L_i at its last visit and the weights U_i. Then
       J_i = P_i - onehot - U_i[L_i],     and what the table did not predict is      e_i = P_new - P_i - U_i[L_new - L_i]      (row never read: P_new - onehot).
   So a payment (U_i changes, the prediction at the last visit does not) writes U_i only. Two classes: one probability residual R, one margin M = l_1 - l_0, one weight.
   THE MATRICES. Shape "Dense", K > 2: only sum_q e_q e_q^T (x) H_q is kept, in the variables N_a - N_K, a < K ("gauge": the function H[.] sees only
   differences of classes): `big`, D x D. The columns of the unknown have sum zero, so the matrix of the step is there scale big + (I - 11^T/K) (x) (prior S + ridge).
   Two classes: 2 scale H + prior S + ridge. Shape "Wide": one matrix H_q per pair and conjugate gradients.
   THE PREDICTED GRADIENT G is computed again after each payment. Between two payments a step -eta N changes it by -eta (H[N] + lam N); H[N] comes from the equation
   of the step, scale H[N] + prior N S + ridge N = m, in the first pass too: no product is needed.
   PRECISION. The means, the matrices and the iterates are in double precision. The table (P, L, U and what the search of the rows out of date needs) is in single
   precision, eight rows at a time: a rounded entry is as good a prediction as any other, since the means follow the entries as they are stored.
   The Cholesky factors, and for D > d_cholesky the products and the preconditioner inside the conjugate gradients, are in single precision when the ridge is at least
   `single` times the largest diagonal entry; the predicted gradient is always computed from the matrices in double precision.
   -DEXACT: the table in double precision (comparison with numpy, update by update). -DPROFILE: seconds by section. */
#include "ct12_loops.c"
#undef REAL
#undef N
#undef V
#undef VL
#undef P
#undef LD
#undef ST
#undef S1
#undef FM
#undef Z0
#undef EMAX
#include <stdio.h>
typedef int64_t i64;
typedef int32_t i32;
typedef uint64_t u64;
typedef __m256d v4;
#define LD _mm256_loadu_pd
#define ST _mm256_storeu_pd
#define S1 _mm256_set1_pd
#define Z0 _mm256_setzero_pd()
#define ADD _mm256_add_pd
#define SUB _mm256_sub_pd
#define MUL _mm256_mul_pd
#define DIV _mm256_div_pd
#define FM _mm256_fmadd_pd
#define MAX_ _mm256_max_pd
#define MIN_ _mm256_min_pd
#define LMIN 690.77552789821368                              /* -log(1e-300) */
#define TINY 1e-12
#define PF(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
#ifdef EXACT
typedef double real;
#define RV __m256d
#define RL 4
#define R(op) _mm256_##op##_pd
#define VEXP vexp_d
#define NOISE 0
#define ELOW -700.0
#else
typedef float real;
#define RV __m256
#define RL 8
#define R(op) _mm256_##op##_ps
#define VEXP vexp_s
#define NOISE 4e-7                                          /* moves of the logits and paths below this (relative) are rounding, not speed */
#define ELOW -86.0f
#endif
#define RS R(set1)
#define RZ R(setzero)()
#define ROUNDR(x) (((x) + RL - 1) & ~(int64_t)(RL - 1))

enum { S_SETUP, S_ROWS, S_CHECK, S_READ, S_MODEL, S_PAY, S_GRAM, S_FACTOR, S_SOLVE, S_STEP, S_N };
#ifdef PROFILE
#define TIC double tic_ = now();
#define TOC(k) { double n_ = now(); t->prof[k] += n_ - tic_; tic_ = n_; }
#else
#define TIC
#define TOC(k)
#endif

typedef struct { void *state; u64 (*next_uint64)(void *); uint32_t (*next_uint32)(void *); double (*next_double)(void *); u64 (*next_raw)(void *); } npgen;
typedef void (*potrf_t)(char *, int *, double *, int *, int *);
/* the options, in the order of ct12.py (OPTIONS) */
typedef struct { double beta1, prior_rows, guard, first, start, again, radius, quantile, check, lng, apart, refresh, tol, share, pay, mass, cg_tol, cg_loose, cg_most, d_cholesky, grow, own_chol, secant, single, column; } opt_t;
typedef struct {
    i64 n, d, K, b, seed;
    const double *X;
    const i32 *y;
    double lam, lr;
    opt_t o;
    npgen *g;                                                /* NULL: the generator of ct12_loops.c */
    i64 eval, maxupd, ngrid;
    const double *grid;                                      /* rows read for a gradient at the checkpoints */
    double fstop, limit;                                     /* limit: the budget, in rows */
    void *dpotrf;
    double *Wout, *cnt, *prof;
    int (*look)(double, double, double, double, double);     /* not NULL: called at the checkpoints with rows read, other reads (in rows), multiplications, updates, bytes; W is in Wout; stops the run if not 0 */
    double seconds;                                          /* the run stops at the first checkpoint after this time */
} ct_args;

#define NBUCKET 2048
#define HEAD 256                                             /* rows judged again at the end of the first pass (option column) */
typedef struct {
    i64 mapped, bytes, n, d, K, Ke, ldw, b, Pq, Pp, Kp, mw, D, nb, size, safe; int wide;
    const double *X; const i32 *y; double lam, lr; opt_t o; npgen *g; potrf_t potrf;
    double *last, *zero;
    /* the table */
    real *tab, *TU; u64 *mask; real *n2, *kn2, *bs, *rowP, *none, *old, *TQ; double th; int single;       /* tab: K = 2: 8 numbers a row (base R M U c at n2 1/base), else P and L (Kp each); TU: weights; kn2 = k |x|^2 */
    real *sa, *so, *st; unsigned char *seen, *todo, *flag;       /* scan: base / radius, own / radius, path at the last visit */
    i32 *wait; i64 nwait;
    /* means */
    double *Jbar, *G, *W, *m, *Nx, *NS, *g_, *A, *B; int haveG;
    double *H, *big, *mat, *dinv, *Sig, *add, *addf, *dS, *rhs, *tmpH, *sq, *count; char *used; double trH, sq_rows, mean2, n2sum, *psum;
    double scale, prior, ridge, first_extra; int exactG;
    /* order */
    i32 *order, *queue, *idx, *oth; i64 pos, left, nq, qpos, n_again, n_long; int first; real *law; double *cum; int havelaw; real *sc;
    i64 t, nseen, refresh, check, next_refresh, next_check;
    double travel, speed, limit, ratio, pb1, share;
    real ring[1032]; i64 nring, pring; int fresh_ratio, bcur; i64 under; uint16_t bk[NBUCKET + 1];
    i32 *slot, *cr, *cdom; real *cxd, *cxs, *cat, *Pl; double *Pc, *Pb; i64 nrare; i32 *lq, hq[HEAD]; double *lv, *lth, hv[HEAD]; int many;      /* option column: rows with a rare coordinate (cr; slot: place in this list + 1, -1: none, 0: not read yet), its column,
                                                                its size, the same over the radius, path of the column at the last visit; paths of the columns: foreseen, now, at the last search */
    /* work */
    double *z, *e, *packB, *packW, *ch, *wk; real *chg, *siz; i32 *pr, *pq; i64 cap; double *u4;
    /* conjugate gradients */
    double *x, *Mx, *Hx, *q, *u, *Mu, *Hu, *yy, *inv, *idi; float *Hs, *invs, *idis, *us; int haveM, haveinv, inv_single;      /* s: copies in single precision, for the inner products and the preconditioner */ double age, renew_at; i64 fresh_steps;
    i64 grads, paid, other, short_, reread, apart, balanced, npay, nfac, ncheck, cg_steps, cg_solves, cg_worst, renewals; double mul;
    double *prof; u64 rng[16];
} T;

INL double hsum(v4 a) { __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)); return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s))); }
INL v4 vabs(v4 a) { return _mm256_andnot_pd(S1(-0.0), a); }
/* log(x), x > 0 normal: x = 2^e m, m in [sqrt(1/2), sqrt 2); log m = 2 artanh s, s = (m - 1)/(m + 1), series in s^2 <= 0.0295 */
INL v4 vlog(v4 x) {
    const __m256i i = _mm256_castpd_si256(x), t = _mm256_add_epi64(i, _mm256_set1_epi64x(0x4000000000000000ll - 0x3fe6a09e667f3bcdll)), k = _mm256_srli_epi64(t, 52);
    const v4 e = SUB(_mm256_castsi256_pd(_mm256_or_si256(k, _mm256_set1_epi64x(0x4330000000000000ll))), S1(4503599627370496.0 + 1024.0));
    const v4 m = _mm256_castsi256_pd(_mm256_sub_epi64(i, _mm256_sub_epi64(_mm256_slli_epi64(k, 52), _mm256_set1_epi64x(0x4000000000000000ll))));
    const v4 s = DIV(SUB(m, S1(1)), ADD(m, S1(1))), w = MUL(s, s);
    v4 p = S1(1.0 / 23);
    for (int j = 21; j >= 3; j -= 2) p = FM(p, w, S1(1.0 / j));
    const v4 s2 = ADD(s, s);
    return FM(e, S1(6.93147180369123816490e-01), FM(e, S1(1.90821492927058770002e-10), FM(MUL(s2, w), p, s2)));
}

/* ---------------------------------------------------------------- random numbers: numpy's stream (as numpy.random.Generator consumes it), or a fast one */
static double unif(T *t) { return t->g ? t->g->next_double(t->g->state) : (wy() >> 11) * 0x1p-53; }
static void permute(T *t, i32 *a, i64 n) {
    if (!t->g) { shuffle(a, n); return; }
    for (i64 i = n - 1; i > 0; i--) {                        /* masked rejection (random_interval) */
        u64 mask = i, v;
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16;
        while ((v = (t->g->next_uint32(t->g->state) & mask)) > (u64)i) ;
        i32 s = a[i]; a[i] = a[v]; a[v] = s;
    }
}
static u64 lemire(npgen *g, uint32_t r) {
    if (!r) return 0;
    uint32_t e = r + 1; u64 m = (u64)g->next_uint32(g->state) * e;
    if ((uint32_t)m < e) { uint32_t th = (UINT32_MAX - r) % e; while ((uint32_t)m < th) m = (u64)g->next_uint32(g->state) * e; }
    return m >> 32;
}
static int cmp32(const void *a, const void *b) { return *(const i32 *)a - *(const i32 *)b; }
/* s distinct rows, at a[0..s) (a: work space of n entries, a permutation of the rows on return when the fast generator is used) */
static void sample(T *t, i32 *a, i64 n, i64 s) {
    if (!t->g) {
        for (i64 i = 0; i < n; i++) a[i] = i;
        for (i64 i = 0; i < s; i++) { i64 j = i + below((uint32_t)wy(), n - i); i32 v = a[i]; a[i] = a[j]; a[j] = v; }
        return;
    }
    npgen *g = t->g;                                         /* Generator.choice(n, s, replace=False), then sorted */
    if (n > 10000 && s > n / 50) {
        for (i64 i = 0; i < n; i++) a[i] = i;
        i64 stop = n - s > 1 ? n - s : 1;
        for (i64 i = n - 1; i >= stop; i--) { i64 j = lemire(g, i); i32 v = a[j]; a[j] = a[i]; a[i] = v; }
        memmove(a, a + n - s, 4 * s);
    } else {
        memset(t->flag, 0, n);
        for (i64 j = n - s, k = 0; j < n; j++, k++) { i64 v = lemire(g, j); if (t->flag[v]) v = j; t->flag[v] = 1; a[k] = v; }
        for (i64 i = s - 1; i >= 1; i--) lemire(g, i);       /* the shuffle, without effect on the set */
        memset(t->flag, 0, n);
    }
    qsort(a, s, 4, cmp32);
}
/* four generators side by side (xoshiro256+, Blackman and Vigna, public domain) for the draws of a payment */
INL __m256i rot(__m256i x, int k) { return _mm256_or_si256(_mm256_slli_epi64(x, k), _mm256_srli_epi64(x, 64 - k)); }
INL v4 unif4(__m256i *s) {
    __m256i r = _mm256_add_epi64(s[0], s[3]), q = _mm256_slli_epi64(s[1], 17);
    s[2] = _mm256_xor_si256(s[2], s[0]); s[3] = _mm256_xor_si256(s[3], s[1]); s[1] = _mm256_xor_si256(s[1], s[2]); s[0] = _mm256_xor_si256(s[0], s[3]);
    s[2] = _mm256_xor_si256(s[2], q); s[3] = rot(s[3], 45);
    return SUB(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(r, 12), _mm256_set1_epi64x(0x3ff0000000000000ll))), S1(1));
}

#ifdef EXACT
#define unifr unif4
#else
INL RV unifr(__m256i *s) {                                   /* eight numbers of 23 bits from the same draw, middle of their interval */
    __m256i r = _mm256_add_epi64(s[0], s[3]), q = _mm256_slli_epi64(s[1], 17);
    s[2] = _mm256_xor_si256(s[2], s[0]); s[3] = _mm256_xor_si256(s[3], s[1]); s[1] = _mm256_xor_si256(s[1], s[2]); s[0] = _mm256_xor_si256(s[0], s[3]);
    s[2] = _mm256_xor_si256(s[2], q); s[3] = rot(s[3], 45);
    return _mm256_sub_ps(_mm256_castsi256_ps(_mm256_or_si256(_mm256_srli_epi32(r, 9), _mm256_set1_epi32(0x3f800000))), _mm256_set1_ps(1 - 0x1p-24f));
}
#endif

/* ---------------------------------------------------------------- symmetric matrices, by blocks of 8 */
INL const double *row(const T *t, i32 e) { return e >= t->safe ? t->last + (e - t->safe) * t->ldw : t->X + (i64)e * t->d; }
INL void ptr8(const double **x, const double *A, i64 ld) { for (int r = 0; r < 8; r++) x[r] = A + r * ld; }
INL __m256i tail(i64 r) { static const i64 m[8] = {-1, -1, -1, -1, 0, 0, 0, 0}; return _mm256_loadu_si256((const __m256i *)(m + 4 - r)); }

INL void tr4(v4 *a) {
    v4 p = _mm256_unpacklo_pd(a[0], a[1]), q = _mm256_unpackhi_pd(a[0], a[1]), r = _mm256_unpacklo_pd(a[2], a[3]), s = _mm256_unpackhi_pd(a[2], a[3]);
    a[0] = _mm256_permute2f128_pd(p, r, 0x20); a[1] = _mm256_permute2f128_pd(q, s, 0x20); a[2] = _mm256_permute2f128_pd(p, r, 0x31); a[3] = _mm256_permute2f128_pd(q, s, 0x31);
}
#ifdef EXACT
INL v4 up4(const real *a) { return LD(a); }
INL RV from_pd(const double *a) { return LD(a); }
INL void to_pd(double *o, RV a) { ST(o, a); }
INL RV rlog(RV x) { return vlog(x); }
INL double rsum(RV a) { return hsum(a); }
INL RV ymask(const i32 *y, const i32 *ix, int h, int m) { return _mm256_cmp_pd(_mm256_cvtepi32_pd(_mm_set_epi32(h + 3 < m ? y[ix[h + 3]] : 0, h + 2 < m ? y[ix[h + 2]] : 0, h + 1 < m ? y[ix[h + 1]] : 0, y[ix[h]])), Z0, _CMP_NEQ_OQ); }
#define TR tr4
INL void rows_in(real *const *r, RV *v) { for (int i = 0; i < 4; i++) { v[i] = LD(r[i]); v[i + 4] = LD(r[i] + 4); } tr4(v); tr4(v + 4); }
INL void rows_out(real *const *r, RV *v) { tr4(v); tr4(v + 4); for (int i = 0; i < 4; i++) { ST(r[i], v[i]); ST(r[i] + 4, v[i + 4]); } }
#else
INL v4 up4(const real *a) { return _mm256_cvtps_pd(_mm_loadu_ps(a)); }
INL RV from_pd(const double *a) { return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(LD(a))), _mm256_cvtpd_ps(LD(a + 4)), 1); }
INL void to_pd(double *o, RV a) { ST(o, _mm256_cvtps_pd(_mm256_castps256_ps128(a))); ST(o + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(a, 1))); }
INL double rsum(RV a) { return hsum(ADD(_mm256_cvtps_pd(_mm256_castps256_ps128(a)), _mm256_cvtps_pd(_mm256_extractf128_ps(a, 1)))); }
INL RV rlog(RV x) {                                          /* as vlog, error about 1e-7 */
    const __m256i i = _mm256_castps_si256(x), e = _mm256_srai_epi32(_mm256_sub_epi32(i, _mm256_set1_epi32(0x3f3504f3)), 23);
    const RV m = _mm256_castsi256_ps(_mm256_sub_epi32(i, _mm256_slli_epi32(e, 23))), s = R(div)(R(sub)(m, RS(1)), R(add)(m, RS(1))), w = R(mul)(s, s);
    RV p = RS(1.f / 9); p = R(fmadd)(p, w, RS(1.f / 7)); p = R(fmadd)(p, w, RS(1.f / 5)); p = R(fmadd)(p, w, RS(1.f / 3));
    const RV s2 = R(add)(s, s); return R(fmadd)(_mm256_cvtepi32_ps(e), RS(0.693147180559945f), R(fmadd)(R(mul)(s2, w), p, s2));
}
INL RV ymask(const i32 *y, const i32 *ix, int h, int m) {
#define Y(i) (i < m ? y[ix[i]] : 0)
    return _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set_epi32(Y(7), Y(6), Y(5), Y(4), Y(3), Y(2), Y(1), Y(0)), _mm256_setzero_si256()));
#undef Y
}
INL void TR(RV *a) {
    RV t0 = _mm256_unpacklo_ps(a[0], a[1]), t1 = _mm256_unpackhi_ps(a[0], a[1]), t2 = _mm256_unpacklo_ps(a[2], a[3]), t3 = _mm256_unpackhi_ps(a[2], a[3]);
    RV t4 = _mm256_unpacklo_ps(a[4], a[5]), t5 = _mm256_unpackhi_ps(a[4], a[5]), t6 = _mm256_unpacklo_ps(a[6], a[7]), t7 = _mm256_unpackhi_ps(a[6], a[7]);
    RV u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xee), u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xee);
    RV u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xee), u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xee);
    a[0] = _mm256_permute2f128_ps(u0, u4, 0x20); a[1] = _mm256_permute2f128_ps(u1, u5, 0x20); a[2] = _mm256_permute2f128_ps(u2, u6, 0x20); a[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    a[4] = _mm256_permute2f128_ps(u0, u4, 0x31); a[5] = _mm256_permute2f128_ps(u1, u5, 0x31); a[6] = _mm256_permute2f128_ps(u2, u6, 0x31); a[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}
INL void rows_in(real *const *r, RV *v) { for (int i = 0; i < 8; i++) v[i] = R(loadu)(r[i]); TR(v); }
INL void rows_out(real *const *r, RV *v) { TR(v); for (int i = 0; i < 8; i++) R(storeu)(r[i], v[i]); }
#endif
/* C (8 x 8, rows ld apart) += sum over r < k of W[8 r + .] B[8 r + .]^T */
static void kern(i64 k, const double *W, const double *B, double *C, i64 ld) {
    for (int h = 0; h < 8; h += 4) {
        v4 a0 = Z0, a1 = Z0, b0 = Z0, b1 = Z0, c0 = Z0, c1 = Z0, d0 = Z0, d1 = Z0;
        for (i64 r = 0; r < k; r++) {
            const v4 p = LD(B + 8 * r), q = LD(B + 8 * r + 4); v4 s;
            s = _mm256_broadcast_sd(W + 8 * r + h); a0 = FM(s, p, a0); a1 = FM(s, q, a1);
            s = _mm256_broadcast_sd(W + 8 * r + h + 1); b0 = FM(s, p, b0); b1 = FM(s, q, b1);
            s = _mm256_broadcast_sd(W + 8 * r + h + 2); c0 = FM(s, p, c0); c1 = FM(s, q, c1);
            s = _mm256_broadcast_sd(W + 8 * r + h + 3); d0 = FM(s, p, d0); d1 = FM(s, q, d1);
        }
        double *c = C + h * ld;
        ST(c, ADD(LD(c), a0)); ST(c + 4, ADD(LD(c + 4), a1)); c += ld; ST(c, ADD(LD(c), b0)); ST(c + 4, ADD(LD(c + 4), b1)); c += ld;
        ST(c, ADD(LD(c), c0)); ST(c + 4, ADD(LD(c + 4), c1)); c += ld; ST(c, ADD(LD(c), d0)); ST(c + 4, ADD(LD(c + 4), d1));
    }
}
#ifndef EXACT
/* the same with the rows in single precision, C stays in double precision */
static void kern_s(i64 k, const float *W, const float *B, double *C, i64 ld) {
    RV a[8]; RV a0 = RZ, a1 = RZ, a2 = RZ, a3 = RZ, a4 = RZ, a5 = RZ, a6 = RZ, a7 = RZ;
    for (i64 r = 0; r < k; r++) {
        const RV p = R(loadu)(B + 8 * r); const float *w = W + 8 * r;
        a0 = R(fmadd)(_mm256_broadcast_ss(w), p, a0); a1 = R(fmadd)(_mm256_broadcast_ss(w + 1), p, a1); a2 = R(fmadd)(_mm256_broadcast_ss(w + 2), p, a2); a3 = R(fmadd)(_mm256_broadcast_ss(w + 3), p, a3);
        a4 = R(fmadd)(_mm256_broadcast_ss(w + 4), p, a4); a5 = R(fmadd)(_mm256_broadcast_ss(w + 5), p, a5); a6 = R(fmadd)(_mm256_broadcast_ss(w + 6), p, a6); a7 = R(fmadd)(_mm256_broadcast_ss(w + 7), p, a7);
    }
    a[0] = a0; a[1] = a1; a[2] = a2; a[3] = a3; a[4] = a4; a[5] = a5; a[6] = a6; a[7] = a7;
    for (int i = 0; i < 8; i++) { double *c = C + i * ld; ST(c, ADD(LD(c), _mm256_cvtps_pd(_mm256_castps256_ps128(a[i])))); ST(c + 4, ADD(LD(c + 4), _mm256_cvtps_pd(_mm256_extractf128_ps(a[i], 1)))); }
}
#endif
#define GR 128
/* H += sum over j < k of w_j x_j x_j^T, x_j the row idx[j] of the data */
static void gram(T *t, double *H, i64 ld, i64 k, const i32 *idx, const double *w) {
    const i64 d = t->d, np = t->ldw / 8, full = d / 8; const int r = d % 8;
    const __m256i m0 = tail(r > 4 ? 4 : r), m1 = tail(r > 4 ? r - 4 : 0);
#ifndef EXACT
    float *B = (float *)t->packB, *Y = (float *)t->packW;
    for (i64 j0 = 0; j0 < k; j0 += GR) {
        const i64 c = k - j0 < GR ? k - j0 : GR;
        for (i64 j = 0; j < c; j++) {
            const double *x = row(t, idx[j0 + j]); const RV s = RS(w[j0 + j]);
            if (j0 + j + 8 < k) { const double *f = row(t, idx[j0 + j + 8]); for (i64 l = 0; l < d && l < 128; l += 8) PF(f + l); }
            float *p = B + 8 * j, *q = Y + 8 * j;
            for (i64 b = 0; b < full; b++, p += 8 * GR, q += 8 * GR) { const RV u = from_pd(x + 8 * b); R(storeu)(p, u); R(storeu)(q, R(mul)(s, u)); }
            if (r) { double y[8]; ST(y, _mm256_maskload_pd(x + 8 * full, m0)); ST(y + 4, r > 4 ? _mm256_maskload_pd(x + 8 * full + 4, m1) : Z0); const RV u = from_pd(y); R(storeu)(p, u); R(storeu)(q, R(mul)(s, u)); }
        }
        for (i64 I = 0; I < np; I++) for (i64 J = 0; J <= I; J++) kern_s(c, Y + I * 8 * GR, B + J * 8 * GR, H + 8 * I * ld + 8 * J, ld);
    }
#else
    double *B = t->packB, *Y = t->packW;
    for (i64 j0 = 0; j0 < k; j0 += GR) {
        const i64 c = k - j0 < GR ? k - j0 : GR;
        for (i64 j = 0; j < c; j++) {
            const double *x = row(t, idx[j0 + j]); const v4 s = S1(w[j0 + j]);
            if (j0 + j + 8 < k) { const double *f = row(t, idx[j0 + j + 8]); for (i64 l = 0; l < d && l < 128; l += 8) PF(f + l); }
            double *p = B + 8 * j, *q = Y + 8 * j;
            for (i64 b = 0; b < full; b++, p += 8 * GR, q += 8 * GR) { v4 u = LD(x + 8 * b), v = LD(x + 8 * b + 4); ST(p, u); ST(p + 4, v); ST(q, MUL(s, u)); ST(q + 4, MUL(s, v)); }
            if (r) { v4 u = _mm256_maskload_pd(x + 8 * full, m0), v = r > 4 ? _mm256_maskload_pd(x + 8 * full + 4, m1) : Z0; ST(p, u); ST(p + 4, v); ST(q, MUL(s, u)); ST(q + 4, MUL(s, v)); }
        }
        for (i64 I = 0; I < np; I++) for (i64 J = 0; J <= I; J++) kern(c, Y + I * 8 * GR, B + J * 8 * GR, H + 8 * I * ld + 8 * J, ld);
    }
#endif
    t->mul += (double)k * (0.5 * d * (d + 1) + d);
}
/* y = A x, order n (a multiple of 8) */
static void symv(const double *A, i64 n, i64 ld, const double *x, double *y) {
    memset(y, 0, 8 * n);
    for (i64 I = 0; I < n; I += 8) {
        const double *r[8]; double z[8];
        ptr8(r, A + I * ld, ld);
        fwd81_d(r, x, I + 8, z);
        if (I) bwd81_d(r, x + I, I, y);
        ST(y + I, ADD(LD(y + I), LD(z))); ST(y + I + 4, ADD(LD(y + I + 4), LD(z + 4)));
    }
}
/* A = L L^T in place (lower triangle by blocks), order n, a multiple of 8; di: inverses of the diagonal of L. Returns 1 if A is not positive definite. */
static int chol(double *A, i64 n, i64 ld, double *di, potrf_t potrf, i64 own) {
    if (n > own) {
        int N = n, L = ld, info; potrf("U", &N, A, &L, &info);   /* rows here = columns there */
        if (info) return 1;
        for (i64 i = 0; i < n; i++) di[i] = 1 / A[i * ld + i];
        return 0;
    }
    for (i64 J = 0; J < n; J += 8) {
        double *LJ = A + J * ld, F[64];
        for (i64 I = J; I < n; I += 8) {
            const double *x[8]; double z[64], Q[64];
            ptr8(x, A + I * ld, ld);
            if (J) fwd_all_d(x, LJ, ld, 8, J, z); else memset(z, 0, sizeof z);
            for (int h = 0; h < 8; h += 4) for (int g = 0; g < 8; g += 4) {
                v4 a[4]; for (int r = 0; r < 4; r++) a[r] = LD(x[h + r] + J + g);
                tr4(a); for (int c = 0; c < 4; c++) ST(Q + (g + c) * 8 + h, SUB(a[c], LD(z + (g + c) * 8 + h)));
            }
            if (I == J) {
                for (int c = 0; c < 8; c++) {
                    double p = Q[c * 9];
                    for (int e = 0; e < c; e++) p -= F[e * 8 + c] * F[e * 8 + c];
                    if (!(p > 0)) return 1;
                    p = sqrt(p); const double ip = di[J + c] = 1 / p; F[c * 9] = p;
                    for (int r = c + 1; r < 8; r++) { double v = Q[c * 8 + r]; for (int e = 0; e < c; e++) v -= F[e * 8 + c] * F[e * 8 + r]; F[c * 8 + r] = v * ip; }
                }
                for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) LJ[r * ld + J + c] = c <= r ? F[c * 8 + r] : 0;
            } else {
                for (int c = 0; c < 8; c++) {
                    v4 a = LD(Q + 8 * c), b = LD(Q + 8 * c + 4);
                    for (int e = 0; e < c; e++) { v4 f = S1(F[e * 8 + c]); a = _mm256_fnmadd_pd(f, LD(Q + 8 * e), a); b = _mm256_fnmadd_pd(f, LD(Q + 8 * e + 4), b); }
                    v4 f = S1(di[J + c]); ST(Q + 8 * c, MUL(f, a)); ST(Q + 8 * c + 4, MUL(f, b));
                }
                for (int h = 0; h < 8; h += 4) for (int g = 0; g < 8; g += 4) {
                    v4 a[4]; for (int c = 0; c < 4; c++) a[c] = LD(Q + (g + c) * 8 + h);
                    tr4(a); for (int r = 0; r < 4; r++) ST(A + (I + h + r) * ld + J + g, a[r]);
                }
            }
        }
    }
    return 0;
}
/* x = (L L^T)^(-1) x */
static void solve(const double *L, i64 n, i64 ld, const double *di, double *x) {
    const double *r[8]; double z[8];
    for (i64 J = 0; J < n; J += 8) {
        ptr8(r, L + J * ld, ld);
        if (J) { fwd81_d(r, x, J, z); for (int i = 0; i < 8; i++) x[J + i] -= z[i]; }
        for (int i = 0; i < 8; i++) { double v = x[J + i]; for (int j = 0; j < i; j++) v -= r[i][J + j] * x[J + j]; x[J + i] = v * di[J + i]; }
    }
    for (i64 J = n - 8; J >= 0; J -= 8) {
        ptr8(r, L + J * ld, ld);
        for (int i = 7; i >= 0; i--) { double v = x[J + i] * di[J + i]; x[J + i] = v; for (int j = 0; j < i; j++) x[J + j] -= r[i][J + j] * v; }
        if (J) { for (int i = 0; i < 8; i++) z[i] = -x[J + i]; bwd81_d(r, z, J, x); }
    }
}
#ifndef EXACT
/* the same two in single precision, rows n apart */
static int chol_s(float *A, i64 n, float *di) {
    for (i64 J = 0; J < n; J += 8) {
        float *LJ = A + J * n, F[64];
        for (i64 I = J; I < n; I += 8) {
            const float *x[8]; float z[64], Q[64]; RV a[8];
            for (int r = 0; r < 8; r++) { x[r] = A + (I + r) * n; a[r] = R(loadu)(x[r] + J); }
            TR(a);
            if (J) { fwd_all_s(x, LJ, n, 8, J, z); for (int c = 0; c < 8; c++) a[c] = R(sub)(a[c], R(loadu)(z + 8 * c)); }
            if (I == J) {
                for (int c = 0; c < 8; c++) R(storeu)(Q + 8 * c, a[c]);
                for (int c = 0; c < 8; c++) {
                    float p = Q[c * 9];
                    for (int e = 0; e < c; e++) p -= F[e * 8 + c] * F[e * 8 + c];
                    if (!(p > 0)) return 1;
                    p = sqrtf(p); const float ip = di[J + c] = 1 / p; F[c * 9] = p;
                    for (int r = c + 1; r < 8; r++) { float v = Q[c * 8 + r]; for (int e = 0; e < c; e++) v -= F[e * 8 + c] * F[e * 8 + r]; F[c * 8 + r] = v * ip; }
                }
                for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) LJ[r * n + J + c] = c <= r ? F[c * 8 + r] : 0;
            } else {
                for (int c = 0; c < 8; c++) { RV v = a[c]; for (int e = 0; e < c; e++) v = R(fnmadd)(RS(F[e * 8 + c]), a[e], v); a[c] = R(mul)(RS(di[J + c]), v); }
                TR(a); for (int r = 0; r < 8; r++) R(storeu)(A + (I + r) * n + J, a[r]);
            }
        }
    }
    return 0;
}
static void solve_s(const float *L, i64 n, const float *di, double *y) {
    const float *r[8]; float z[8], x[n];
    for (i64 J = 0; J < n; J += 8) R(storeu)(x + J, from_pd(y + J));
    for (i64 J = 0; J < n; J += 8) {
        for (int i = 0; i < 8; i++) r[i] = L + (J + i) * n;
        if (J) { fwd81_s(r, x, J, z); for (int i = 0; i < 8; i++) x[J + i] -= z[i]; }
        for (int i = 0; i < 8; i++) { float v = x[J + i]; for (int j = 0; j < i; j++) v -= r[i][J + j] * x[J + j]; x[J + i] = v * di[J + i]; }
    }
    for (i64 J = n - 8; J >= 0; J -= 8) {
        for (int i = 0; i < 8; i++) r[i] = L + (J + i) * n;
        for (int i = 7; i >= 0; i--) { float v = x[J + i] * di[J + i]; x[J + i] = v; for (int j = 0; j < i; j++) x[J + j] -= r[i][J + j] * v; }
        if (J) { for (int i = 0; i < 8; i++) z[i] = -x[J + i]; bwd81_s(r, z, J, x); }
    }
    for (i64 J = 0; J < n; J += 8) to_pd(y + J, R(loadu)(x + J));
}
static void symv_s(const float *A, i64 n, const float *x, float *y) {
    memset(y, 0, 4 * n);
    for (i64 I = 0; I < n; I += 8) {
        const float *r[8]; float z[8]; for (int i = 0; i < 8; i++) r[i] = A + (I + i) * n;
        fwd81_s(r, x, I + 8, z);
        if (I) bwd81_s(r, x + I, I, y);
        R(storeu)(y + I, R(add)(R(loadu)(y + I), R(loadu)(z)));
    }
}
#endif
/* the numbers of x whose bit is set in m, side by side at o; returns how many */
static i32 LUT[16][8];
static void lut(void) { for (int m = 0; m < 16; m++) { int c = 0; for (int b = 0; b < 4; b++) if (m >> b & 1) { LUT[m][2 * c] = 2 * b; LUT[m][2 * c + 1] = 2 * b + 1; c++; } } }
INL i64 press(double *o, v4 x, int m) { ST(o, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(x), _mm256_loadu_si256((const __m256i *)LUT[m])))); return __builtin_popcount(m); }
/* the k-th largest of a[0..n), k >= 1; a is kept; work: 3 n + 32 numbers */
static double kth(const double *a, i64 n, i64 k, double *work) {
    double *hi = work, *lo = work + n + 8, *no = lo + n + 8, c[32]; const double *x = a;
    while (n > 24) {
        double p[5]; for (int i = 0; i < 5; i++) p[i] = x[(2 * i + 1) * n / 10];
        for (int i = 1; i < 5; i++) for (int j = i; j && p[j] > p[j - 1]; j--) { double v = p[j]; p[j] = p[j - 1]; p[j - 1] = v; }
        const double pv = p[k * 6 < n ? 1 : k * 6 > 5 * n ? 3 : 2]; const v4 q = S1(pv); i64 nh = 0, nl = 0, j = 0;
        for (; j + 4 <= n; j += 4) { const v4 v = LD(x + j); nh += press(hi + nh, v, _mm256_movemask_pd(_mm256_cmp_pd(v, q, _CMP_GT_OQ))); nl += press(lo + nl, v, _mm256_movemask_pd(_mm256_cmp_pd(v, q, _CMP_LT_OQ))); }
        for (; j < n; j++) { const double v = x[j]; if (v > pv) hi[nh++] = v; else if (v < pv) lo[nl++] = v; }
        if (k <= nh) { x = hi; n = nh; } else if (k > n - nl) { k -= n - nl; x = lo; n = nl; } else return pv;
        double *v = no; no = (double *)x; if (x == hi) hi = v; else lo = v;      /* the piece kept is read, the two others are written */
    }
    for (i64 i = 0; i < n; i++) { double v = x[i]; i64 j = i; for (; j && c[j - 1] < v; j--) c[j] = c[j - 1]; c[j] = v; }
    return c[k - 1];
}
/* keys (64 bits, increasing) */
static void sort64(u64 *a, i64 n) {
    while (n > 24) {
        u64 x = a[0], y = a[n / 2], z = a[n - 1], p = x < y ? (y < z ? y : x < z ? z : x) : (x < z ? x : y < z ? z : y); i64 i = 0, j = n - 1;
        while (i <= j) { while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j) { u64 v = a[i]; a[i] = a[j]; a[j] = v; i++; j--; } }
        if (j + 1 < n - i) { sort64(a, j + 1); a += i; n -= i; } else { sort64(a + i, n - i); n = j + 1; }
    }
    for (i64 i = 1; i < n; i++) { u64 v = a[i]; i64 j = i; for (; j && a[j - 1] > v; j--) a[j] = a[j - 1]; a[j] = v; }
}

/* ---------------------------------------------------------------- which rows are read */
static void data_moment(T *t) {
    const double c = 1 / t->sq_rows, m = t->first ? t->mean2 / t->d : 0;
    for (i64 j = 0; j < t->ldw; j += 4) {
        v4 r = FM(LD(t->sq + j), S1(c), DIV(S1(m), ADD(S1(1), LD(t->count + j))));
        ST(t->add + j, MAX_(Z0, SUB(r, LD(t->dS + j))));
    }
    if (t->ldw > t->d) for (i64 j = t->d; j < t->ldw; j++) t->add[j] = 0;
}
/* Quantile of the last 1,024 ratios (linear interpolation, as numpy). The ratios are counted in buckets, 64 per factor 2 between 2^-16 and 2^16; the bucket of
   the rank looked for is followed from call to call, and only the numbers of this bucket (and of the next one) are compared. */
INL int bucket(real v) { union { double d; i64 i; } u = {.d = v}; const i64 b = (u.i >> 46) - ((1023ll - 16) << 6); return b < 0 ? 0 : b >= NBUCKET ? NBUCKET - 1 : b; }
INL double edge(int b) { union { double d; i64 i; } u = {.i = (b + ((1023ll - 16) << 6)) << 46}; return b <= 0 ? -1 : b >= NBUCKET ? 1e29 : u.d; }
static void ring_push(T *t, double v) {
    real *p = t->ring + t->pring;
    if (t->nring >= 1024) { const int o = bucket(*p); t->bk[o]--; t->under -= o < t->bcur; }
    *p = v; const int b = bucket(*p); t->bk[b]++; t->under += b < t->bcur;
    t->pring = (t->pring + 1) & 1023; t->nring++; t->fresh_ratio = 1;
}
/* option column. A coordinate is rare when its square is more than 16 times the mean square of its column (16.000001: no tie on one-hot columns; over the rows read so far; the first 256 rows are judged again at the end of the pass). The common path does not see a move along the column of a few rows, so these rows
   also follow the path of the column of their longest coordinate. The first 256 rows are judged with the mean squares of all the rows: their longest coordinate is
   kept (hv, hq) from the time when they are read, so that no row is looked at again. */
INL void stamp(T *t, i32 i, real ir) { const i32 p = t->slot[i]; if (p > 0) { t->cxs[p - 1] = t->cxd[p - 1] * ir; t->cat[p - 1] = t->Pc[t->cdom[p - 1]]; } }
static double longest(const double *x, i64 d, i32 *q) {     /* largest |x_j|, and its place (the first one) */
    v4 a = Z0, b = Z0, c = Z0, e = Z0; double top[4]; i64 j = 0, i = 0;
    for (; j + 16 <= d; j += 16) { a = MAX_(a, vabs(LD(x + j))); b = MAX_(b, vabs(LD(x + j + 4))); c = MAX_(c, vabs(LD(x + j + 8))); e = MAX_(e, vabs(LD(x + j + 12))); }
    for (; j + 4 <= d; j += 4) a = MAX_(a, vabs(LD(x + j)));
    ST(top, MAX_(MAX_(a, b), MAX_(c, e))); double big = fmax(fmax(top[0], top[1]), fmax(top[2], top[3])); for (; j < d; j++) big = fmax(big, fabs(x[j]));
    const v4 is = S1(big);
    for (int f = 0; i + 4 <= d; i += 4) if ((f = _mm256_movemask_pd(_mm256_cmp_pd(vabs(LD(x + i)), is, _CMP_EQ_OQ)))) { i += __builtin_ctz(f); break; }
    while (fabs(x[i]) != big) i++;
    *q = i; return big;
}
INL int above(const double *x, const double *th, i64 d) {   /* is a square above the threshold of its column? */
    v4 a = Z0; i64 j = 0; int any = 0;
    for (; j + 4 <= d; j += 4) { const v4 v = LD(x + j); a = _mm256_or_pd(a, _mm256_cmp_pd(MUL(v, v), LD(th + j), _CMP_GT_OQ)); }
    for (; j < d; j++) any |= x[j] * x[j] > th[j];
    return any | _mm256_movemask_pd(a);
}
static void rare(T *t, const i32 *ix, i64 m, int late) {     /* rows just read, in the first pass; late: the first rows again, at the end of the pass (visit unknown: path since the start) */
    for (i64 r = 0; r < m; r++) if (t->slot[ix[r]] == -late) {
        const i32 i = ix[r]; const i32 q = late ? t->hq[r] : t->lq[r]; t->slot[i] = -1; if (q < 0) continue;
        const double v = late ? t->hv[r] : t->lv[r];
        if (v * v > 16.000001 * t->sq[q] / t->sq_rows) {
            const i64 p = t->nrare++; const real base = t->K == 2 ? t->tab[8 * (i64)i] : t->bs[i];
            t->cr[p] = i; t->cdom[p] = q; t->cxd[p] = v; t->slot[i] = p + 1; stamp(t, i, base > 0 ? t->sa[i] / base : 0); if (late) t->cat[p] = 0;
        }
    }
}
static double quantile(T *t) {
    const i64 N = t->nring < 1024 ? t->nring : 1024; const double h = t->o.quantile * (N - 1); const i64 k = (i64)h; const double f = h - k;
    while (t->under > k) t->under -= t->bk[--t->bcur];
    while (t->under + t->bk[t->bcur] <= k) t->under += t->bk[t->bcur++];
    int e = t->bcur; i64 upto = t->under + t->bk[e]; while (upto <= k + 1 && upto < N) upto += t->bk[++e];
    double a[1032]; i64 c = 0; const RV lo = R(set1)(edge(t->bcur)), hi = R(set1)(edge(e + 1));
    for (i64 i = 0; i < N; i += RL) {
        const RV v = R(loadu)(t->ring + i);
        for (int m = R(movemask)(R(and)(R(cmp)(v, lo, _CMP_GE_OQ), R(cmp)(v, hi, _CMP_LT_OQ))); m; m &= m - 1) a[c++] = t->ring[i + __builtin_ctz(m)];     /* entries beyond N: 1e30 */
    }
    const i64 r = k - t->under; double w[3200], x, y;        /* the numbers of rank r and r + 1 from below */
    if (c > 40) { x = kth(a, c, c - r, w); y = r + 1 < c ? kth(a, c, c - r - 1, w) : x; }
    else { for (i64 i = 0; i < c; i++) { double v = a[i]; i64 j = i; for (; j && a[j - 1] > v; j--) a[j] = a[j - 1]; a[j] = v; } x = a[r]; y = r + 1 < c ? a[r + 1] : x; }
    return f >= 0.5 ? y - (y - x) * (1 - f) : x + (y - x) * f;
}
/* the rows whose logits will have moved by more than their radius before the next check, in increasing order, the worst `most` if there are more; sets the longest step */
static i64 out_of_date(T *t, i64 most) {
    const i64 n = t->n; i64 k = 0; double sum = 0, cut = 1;
    const RV rat = R(set1)(t->ratio), Tv = R(set1)(t->travel + t->check * t->speed), one = R(set1)(1);
    const int col = t->o.column && !t->first; i64 ties = 0;
    if (t->o.column) for (i64 j = 0; j < t->d; j++) { t->Pl[j] = 2 * t->Pc[j] - t->Pb[j]; t->Pb[j] = t->Pc[j]; }      /* as far ahead as since the last search */
    for (i64 i0 = 0; i0 < n; i0 += 1024) {
        const i64 i1 = i0 + 1024 < n ? i0 + 1024 : n; RV p0 = R(setzero)(), p1 = R(setzero)();
        for (i64 i = i0; i < i1; i += 2 * RL) {
            RV q0 = R(max)(R(mul)(rat, R(loadu)(t->sa + i)), R(loadu)(t->so + i)), q1 = R(max)(R(mul)(rat, R(loadu)(t->sa + i + RL)), R(loadu)(t->so + i + RL));
            p0 = R(add)(p0, q0); p1 = R(add)(p1, q1);
            q0 = R(mul)(q0, R(sub)(Tv, R(loadu)(t->st + i))); q1 = R(mul)(q1, R(sub)(Tv, R(loadu)(t->st + i + RL)));
            R(storeu)(t->sc + i, q0); R(storeu)(t->sc + i + RL, q1);
            k += __builtin_popcount(R(movemask)(R(cmp)(q0, one, _CMP_GT_OQ)) | R(movemask)(R(cmp)(q1, one, _CMP_GT_OQ)) << RL);
        }
        real s[RL]; R(storeu)(s, R(add)(p0, p1)); for (int b = 0; b < RL; b++) sum += s[b];
    }
    if (col) for (i64 p = 0; p < t->nrare; p++) {
        const real v = t->cxs[p] * (t->Pl[t->cdom[p]] - t->cat[p]);
        if (v > 1) { real *u = t->sc + t->cr[p]; k += !(*u > 1); if (v > *u) *u = v; }
    }
    t->limit = t->b / fmax(sum, 1e-300);
    t->ncheck++; t->mul += 3.0 * n + (t->o.column ? t->d + t->nrare : 0);
    if (!k) return 0;
    if (k > most) {
        double *a = malloc(32 * k + 1024); i64 c = 0;
        for (i64 i = 0; i < n; i += 4) {
            const v4 v = up4(t->sc + i);
            c += press(a + c, v, _mm256_movemask_pd(_mm256_cmp_pd(v, S1(1), _CMP_GT_OQ)));
        }
        cut = kth(a, k, most, a + k + 8); free(a); ties = most;
        for (i64 i = 0; i < n; i += RL) ties -= __builtin_popcount(R(movemask)(R(cmp)(R(loadu)(t->sc + i), R(set1)(cut), _CMP_GT_OQ)));
    }
    const RV cu = R(set1)(cut); const i64 up = k > most ? most : k; i64 q = 0;
    for (i64 i = 0; i < n && q < up; i += RL) {
        const RV v = R(loadu)(t->sc + i);
        for (int m = R(movemask)(k > most ? R(cmp)(v, cu, _CMP_GE_OQ) : R(cmp)(v, cu, _CMP_GT_OQ)); m && q < up; m &= m - 1) {
            const i64 j = i + __builtin_ctz(m);
            if (k <= most || t->sc[j] > (real)cut || ties-- > 0) t->queue[q++] = j;      /* equal scores at the cut: the first rows */
        }
    }
    return q;
}
/* t->idx: *n1 new rows of the pass, then *n2 other rows (entries out of date, long rows) */
static void rows(T *t, i64 *n1, i64 *n2) {
    const i64 n = t->n, b = t->b;
    for (;;) {
        if (t->pos >= n) {
            if (t->first) {
                double m2 = 0, m4 = 0;
                t->first = 0; data_moment(t);
                if (t->o.column) rare(t, t->order, n < HEAD ? n : HEAD, 1);
                for (i64 i = 0; i < n; i++) { const double v = t->n2[i]; m2 += v; m4 += v * v; }
                m2 /= n; m4 /= n; t->n_long = (i64)rint(b * t->o.lng * (1 - m2 * m2 / m4));
            }
            t->pos = 0; t->left = n;
            if (t->g) for (i64 i = 0; i < n; i++) t->order[i] = i;
            permute(t, t->order, n); memset(t->todo, 1, n);
        }
        if (t->t >= t->next_check && t->nseen) {
#ifdef PROFILE
            const double c0 = now();
#endif
            if (t->fresh_ratio) { t->ratio = quantile(t); t->fresh_ratio = 0; }
            t->nq = out_of_date(t, (i64)(t->o.again * b * t->check)); t->qpos = 0;
            permute(t, t->queue, t->nq);
            const i64 a = (i64)(t->o.again * b), c = (t->nq + t->check - 1) / t->check;
            t->n_again = a < c ? a : c; t->next_check = t->t + t->check; t->reread += t->nq;
#ifdef PROFILE
            const double c1 = now() - c0; t->prof[S_CHECK] += c1; t->prof[S_ROWS] -= c1;
#endif
        }
        i64 k = t->nq - t->qpos < t->n_again ? t->nq - t->qpos : t->n_again; i32 *ex = t->oth;
        memcpy(ex, t->queue + t->qpos, 4 * k); t->qpos += k;
        if (t->n_long) {
            const i64 nb = (n + 15) / 16;
            if (!t->havelaw || t->t % t->refresh == 0) {
                v4 s0 = Z0; for (i64 i = 0; i < n; i += 4) s0 = ADD(s0, up4(t->kn2 + i));
                const double sk = hsum(s0); double c = 0;
                const RV base = RS(0.1 / n), f = RS(0.45 / sk), e = RS(0.45 / t->n2sum);
                for (i64 q = 0; q < nb; q++) {
                    RV p = RZ;
                    for (i64 i = 16 * q; i < 16 * q + 16; i += RL) { RV w = R(fmadd)(f, R(loadu)(t->kn2 + i), R(fmadd)(e, R(loadu)(t->n2 + i), base)); R(storeu)(t->law + i, w); p = R(add)(p, w); }
                    if (q == nb - 1) { double w = 0; for (i64 i = 16 * q; i < n; i++) w += t->law[i]; c += w; } else c += rsum(p);
                    t->cum[q] = c;
                }
                t->havelaw = 1; t->mul += 2.0 * n;
            }
            i32 dr[t->n_long];
            const double top = t->cum[nb - 1];
            for (i64 j = 0; j < t->n_long; j++) {
                double v = unif(t) * top; const double *c = t->cum; i64 len = nb;
                while (len > 1) { i64 h = len / 2; c = c[h - 1] <= v ? c + h : c; len -= h; }
                i64 q = c - t->cum; if (q >= nb) q = nb - 1;
                if (q) v -= t->cum[q - 1];
                i64 i = 16 * q; while (i < 16 * q + 15 && i < n - 1 && (v -= t->law[i]) >= 0) i++;
                dr[j] = i;
            }
            if (t->g) {
                memcpy(ex + k, dr, 4 * t->n_long); k += t->n_long; qsort(ex, k, 4, cmp32);
                i64 q = 0; for (i64 j = 0; j < k; j++) if (!q || ex[j] != ex[q - 1]) ex[q++] = ex[j];
                k = q;
            } else {
                for (i64 j = 0; j < k; j++) t->flag[ex[j]] |= 2;
                for (i64 j = 0; j < t->n_long; j++) if (!(t->flag[dr[j]] & 2)) { t->flag[dr[j]] |= 2; ex[k++] = dr[j]; }
                for (i64 j = 0; j < k; j++) t->flag[ex[j]] &= ~2;
            }
        }
        for (i64 j = 0; j < k; j++) { t->left -= t->todo[ex[j]]; t->todo[ex[j]] = 0; }
        i64 take = b - k > 1 ? b - k : 1, m = 0; if (take > n - t->pos) take = n - t->pos;
        for (i64 j = t->pos; j < t->pos + take; j++) { const i32 i = t->order[j]; t->idx[m] = i; m += t->todo[i]; t->todo[i] = 0; }
        t->pos += take;
        memcpy(t->idx + m, ex, 4 * k);
        if (m + k) { *n1 = m; *n2 = k; return; }
    }
}

/* ---------------------------------------------------------------- first moment */
/* eight rows read in the first pass: their lengths, the squares of the columns, how often a column is not zero */
static void meet8(const double *const *x, i64 d, double *n2, double *sq, double *ct) {
    v4 a[8]; for (int r = 0; r < 8; r++) a[r] = Z0;
    for (i64 j = 0; j < d; j += 4) {
        const __m256i m = tail(d - j < 4 ? d - j : 4); v4 s = Z0, c = LD(ct + j);
#pragma GCC unroll 8
        for (int r = 0; r < 8; r++) { v4 v = _mm256_maskload_pd(x[r] + j, m), w = MUL(v, v); a[r] = ADD(a[r], w); s = ADD(s, w); c = ADD(c, _mm256_and_pd(_mm256_cmp_pd(v, Z0, _CMP_NEQ_OQ), S1(1))); }
        ST(sq + j, ADD(LD(sq + j), s)); ST(ct + j, c);
    }
    hsum4_d(a[0], a[1], a[2], a[3], n2); hsum4_d(a[4], a[5], a[6], a[7], n2 + 4);
}
/* 1 / log(1 + 2 radius / sqrt(2 k)): inverse of the distance that the logits of a row may travel, up to its speed */
INL RV inv_radius(const T *t, RV k) {
    const RV c = R(min)(RS(1), R(max)(RS(2e-12), R(add)(k, k)));
    return R(div)(RS(1), rlog(R(add)(RS(1), R(div)(RS(2 * t->o.radius), R(sqrt)(c)))));
}
INL RV rabs(RV a) { return R(andnot)(RS(-0.0), a); }
/* scores in z -> what the table did not predict, in e (class a, row r at 8 a + r); the table is brought up to date. nn: |x|^2 of the rows, in the first pass. Two classes. */
static void table2(T *t, const i32 *ix, int m, const double *z, const double *nn, double *e) {
    const int col = t->nrare > 0;
    for (int h = 0; h < 8; h += RL) {
        if (h >= m) { for (int i = 0; i < RL; i++) e[h + i] = 0; continue; }
        real *r[RL], pad[8]; RV v[8]; for (int i = 0; i < 8; i++) pad[i] = 0;
        for (int i = 0; i < RL; i++) r[i] = h + i < m ? t->tab + 8 * (i64)ix[h + i] : pad;
        rows_in(r, v);                                       /* base R M U c at n2 1/base */
        const RV one = RS(1), low = RS(1e-12), tr = RS(t->travel), y1 = ymask(t->y, ix, h, m);
        const RV was = R(cmp)(v[6], RZ, _CMP_GT_OQ);
        if (nn) { v[6] = from_pd(nn + h); v[0] = R(sqrt)(R(mul)(v[6], RS(1 / t->mean2))); v[7] = R(div)(one, R(max)(low, v[0])); }
        RV M = from_pd(z + h); M = R(max)(RS(-LMIN), R(min)(RS(LMIN), R(add)(M, M)));
        const RV up = R(cmp)(M, RZ, _CMP_GE_OQ), E = VEXP(R(max)(RS(ELOW), R(sub)(RZ, rabs(M)))), big = R(div)(one, R(add)(one, E)), sml = R(mul)(E, big);
        const RV p1 = R(blendv)(sml, big, up), p0 = R(blendv)(big, sml, up), Rn = R(blendv)(p1, R(sub)(RZ, p0), y1), c = R(mul)(big, sml), dM = R(sub)(M, v[2]);
        double ee[8]; to_pd(ee, R(fnmadd)(v[3], dM, R(sub)(Rn, v[1])));
#ifdef EXACT
        const RV k = MAX_(Z0, SUB(one, FM(big, big, MUL(sml, sml))));      /* 1 - |p|^2 as numpy rounds it */
#else
        const RV k = R(add)(c, c);
#endif
        const RV ir = inv_radius(t, k), own = R(div)(R(max)(RZ, R(sub)(rabs(dM), R(mul)(RS(NOISE), R(add)(RS(4), rabs(M))))), R(max)(R(max)(low, R(mul)(RS(NOISE), tr)), R(sub)(tr, v[5])));
        real kn[RL], sa[RL], so[RL], rl[RL], len[RL], irs[RL]; R(storeu)(irs, ir);
        R(storeu)(kn, R(mul)(k, v[6])); R(storeu)(sa, R(mul)(v[0], ir)); R(storeu)(so, R(mul)(own, ir)); R(storeu)(rl, R(mul)(own, v[7])); R(storeu)(len, v[6]);
        RV cw = c;
        if (t->o.secant) {                                   /* mean curvature between the two visits, when it exceeds the curvature at both (by more than 0.1 %); it is then forgotten by halves */
            const RV a = rabs(v[1]), co = R(mul)(a, R(sub)(one, a)), far = R(cmp)(rabs(dM), RS(1e-3), _CMP_GT_OQ), se = R(div)(R(sub)(Rn, v[1]), R(blendv)(one, dM, far));
            const RV half = R(mul)(RS(0.5), v[4]), held = R(and)(half, R(and)(R(cmp)(v[4], R(mul)(RS(1.0005), co), _CMP_GT_OQ), R(cmp)(half, R(mul)(RS(1.001), c), _CMP_GT_OQ)));
            cw = R(max)(R(blendv)(c, se, R(and)(R(and)(was, far), R(cmp)(se, R(mul)(RS(1.001), R(max)(c, co)), _CMP_GT_OQ))), R(and)(was, held));
        }
        v[1] = Rn; v[2] = M; v[4] = cw; v[5] = tr; rows_out(r, v);
        const real at = t->travel;
        for (int i = 0; i < RL; i++) {
            if (h + i >= m) { e[h + i] = 0; continue; }
            const i32 j = ix[h + i];
            e[h + i] = ee[i]; t->kn2[j] = kn[i]; t->sa[j] = sa[i]; t->st[j] = at; if (col) stamp(t, j, irs[i]);
            if (t->seen[j]) { t->so[j] = so[i]; ring_push(t, rl[i]); } else { t->seen[j] = 1; t->nseen++; t->n2[j] = len[i]; }
            if (!(t->flag[j] & 1)) { t->flag[j] |= 1; t->wait[t->nwait++] = j; }
        }
    }
}
/* the same, K > 2. A row of the table is Kp probabilities, then Kp log-probabilities (padding: zero). */
static void tableK(T *t, const i32 *ix, int m, const double *restrict z, const double *nn, double *e) {
    const i64 K = t->K, Kp = t->Kp; real p[8 * Kp], l[8 * Kp], f[8 * Kp], ks[8], ir[8]; double mx[8];
    for (i64 v = 8 * K; v < 8 * Kp; v += RL) { R(storeu)(p + v, RZ); R(storeu)(l + v, RZ); }
    for (int h = 0; h < 8; h += 4) { v4 x = LD(z + h); for (i64 a = 1; a < K; a++) x = MAX_(x, LD(z + 8 * a + h)); ST(mx + h, x); }
    for (int h = 0; h < 8; h += RL) {
        RV s = RZ, s2 = RZ;
        for (i64 a = 0; a < K; a++) {
            double d[8]; for (int i = 0; i < RL; i += 4) ST(d + i, SUB(LD(z + 8 * a + h + i), LD(mx + h + i)));
            const RV v = from_pd(d), x = VEXP(R(max)(RS(ELOW), v)); s = R(add)(s, x); R(storeu)(l + 8 * a + h, v); R(storeu)(p + 8 * a + h, x);
        }
        const RV ls = rlog(s), is = R(div)(RS(1), s);
        for (i64 a = 0; a < K; a++) { const RV x = R(mul)(R(loadu)(p + 8 * a + h), is); R(storeu)(p + 8 * a + h, x); s2 = R(fmadd)(x, x, s2); R(storeu)(l + 8 * a + h, R(max)(RS(-LMIN), R(sub)(R(loadu)(l + 8 * a + h), ls))); }
        const RV k = R(max)(RZ, R(sub)(RS(1), s2)); R(storeu)(ks + h, k); R(storeu)(ir + h, inv_radius(t, k));
    }
    for (int h = 0; h < 8 && h < m; h += RL) for (i64 a = 0; a < Kp; a += RL) {     /* one row after the other */
        RV u[RL], v[RL]; for (int c = 0; c < RL; c++) { u[c] = R(loadu)(p + 8 * (a + c) + h); v[c] = R(loadu)(l + 8 * (a + c) + h); }
        TR(u); TR(v);
        for (int r = 0; r < RL; r++) { real *P = t->rowP + (h + r) * 2 * Kp + a; R(storeu)(P, u[r]); R(storeu)(P + Kp, v[r]); }
    }
    const RV half = RS(0.5);
    for (int r = 0; r < m; r++) {
        const i32 i = ix[r]; real *P = t->tab + 2 * Kp * (i64)i, *L = P + Kp, *F = f + r * Kp; const real *pn = t->rowP + r * 2 * Kp, *ln = pn + Kp;
        if (r + 2 < m) for (i64 a = 0; a < 2 * Kp; a += 64 / sizeof(real)) PF(t->tab + 2 * Kp * (i64)ix[r + 2] + a);
        if (!t->seen[i]) {
            t->n2[i] = nn[r]; t->bs[i] = sqrt(nn[r] / t->mean2);
            for (i64 v = 0; v < Kp; v += RL) { const RV x = R(loadu)(pn + v); R(storeu)(P + v, x); R(storeu)(F + v, x); R(storeu)(L + v, R(loadu)(ln + v)); for (int q = 0; q < RL; q += 4) ST(t->psum + v + q, ADD(LD(t->psum + v + q), up4(pn + v + q))); }
            F[t->y[i]] -= 1; t->seen[i] = 1; t->nseen++; t->so[i] = 0;
        } else {
            real dl[Kp], av[Kp]; RV s1 = RZ, s0 = RZ, top = RZ; const double base = t->bs[i];
            for (i64 v = 0; v < Kp; v += RL) {
                const RV x = R(loadu)(pn + v), o = R(loadu)(P + v), d = R(sub)(R(loadu)(ln + v), R(loadu)(L + v)), g = R(sub)(x, o), w = R(mul)(half, R(add)(x, o));
                R(storeu)(F + v, g); for (int q = 0; q < RL; q += 4) ST(t->psum + v + q, ADD(LD(t->psum + v + q), up4(F + v + q)));
                R(storeu)(P + v, x); R(storeu)(L + v, R(loadu)(ln + v)); R(storeu)(dl + v, d); R(storeu)(av + v, w); R(storeu)(t->old + v, o);
                s0 = R(add)(s0, w); s1 = R(fmadd)(w, d, s1); top = R(max)(top, w);
            }
            real tq[RL], pt = 0; R(storeu)(tq, top); for (int q = 0; q < RL; q++) pt = tq[q] > pt ? tq[q] : pt;
            /* mean square move over the pairs of classes with weights p_a p_c = S0 sum p_a (move_a - mean)^2; sum of the weights: from the classes other than the largest */
            const double w0 = rsum(s0); const RV mean = RS(rsum(s1) / w0), big = RS(pt); RV s2 = RZ, q1 = RZ, q2 = RZ; int nt = 0;
            for (i64 v = 0; v < Kp; v += RL) {
                const RV w = R(loadu)(av + v), d = R(sub)(R(loadu)(dl + v), mean), is = R(cmp)(w, big, _CMP_EQ_OQ), y = R(andnot)(is, w);
                nt += __builtin_popcount(R(movemask)(is)); s2 = R(fmadd)(R(mul)(w, d), d, s2); q1 = R(add)(q1, y); q2 = R(fmadd)(y, y, q2);
            }
            const double pd = pt, q = rsum(q1) + (nt - 1) * pd, qq = rsum(q2) + (nt - 1) * pd * pd, w = pd * q + 0.5 * (q * q - qq);
            if (t->o.secant) {                               /* the same for K classes: Q holds the averages of the probabilities, times what makes the change of the residual along the move exact */
                real *Q = t->TQ + Kp * (i64)i; double held = 0, se = 0, sc = 0; const double least = 1.001 * fmax(ks[r], t->kn2[i] / t->n2[i]), m2 = w0 * rsum(s2);
                if (t->flag[i] & 4) { double a = 0, b = 0; for (i64 v = 0; v < K; v++) { a += Q[v]; b += Q[v] * Q[v]; } held = 0.5 * (a * a - b); }
                if (2 * w > least && m2 > 1e-6 * w) {
                    RV g = RZ; for (i64 v = 0; v < Kp; v += RL) g = R(fmadd)(R(sub)(R(loadu)(pn + v), R(loadu)(t->old + v)), R(loadu)(dl + v), g);
                    sc = rsum(g) / m2; se = 2 * w * sc; if (!(se > least)) se = 0;
                }
                t->flag[i] &= ~4;
                if (se > 0 && se >= held) { const RV f = RS(sqrt(sc)); for (i64 v = 0; v < Kp; v += RL) R(storeu)(Q + v, R(mul)(f, R(loadu)(av + v))); t->flag[i] |= 4; }
                else if (held > 1.001 * ks[r]) { const RV f = RS(sqrt(0.5)); for (i64 v = 0; v < Kp; v += RL) R(storeu)(Q + v, R(mul)(f, R(loadu)(Q + v))); t->flag[i] |= 4; }
            }
            const double own = w > 1e-37 ? fmax(0, sqrt(w0 * rsum(s2) / w) - 5 * NOISE) / fmax(t->travel - t->st[i], fmax(1e-12, NOISE * t->travel)) : 0;
            const real *U = t->TU + t->Pp * i; const u64 *mk = t->mask + t->mw * i;
            for (i64 b = 0; b < t->mw; b++) for (u64 v = mk[b]; v; v &= v - 1) {
                const i64 j = 64 * b + __builtin_ctzll(v); const i32 a = t->pq[2 * j], c = t->pq[2 * j + 1]; const real x = U[j] * (dl[a] - dl[c]);
                F[a] -= x; F[c] += x; t->mul += 1;
            }
            t->so[i] = own * ir[r]; ring_push(t, own / fmax(base, 1e-12));
        }
        t->kn2[i] = ks[r] * t->n2[i]; t->sa[i] = t->bs[i] * ir[r]; t->st[i] = t->travel; if (t->nrare) stamp(t, i, ir[r]);
        if (!(t->flag[i] & 1)) { t->flag[i] |= 1; t->wait[t->nwait++] = i; }
    }
    for (i64 v = m * Kp; v < 8 * Kp; v += RL) R(storeu)(f + v, RZ);
    for (int h = 0; h < 8; h += RL) for (i64 a = 0; a < Kp; a += RL) {
        RV u[RL]; for (int r = 0; r < RL; r++) u[r] = R(loadu)(f + (h + r) * Kp + a);
        TR(u); for (int c = 0; c < RL && a + c < K; c++) to_pd(e + 8 * (a + c) + h, u[c]);
    }
}
/* rows ix[0..m) are read at W: Acc = sum of e_i x_i^T */
static void read_rows(T *t, const i32 *ix, i64 m, i64 ahead, double *Acc, int meet, double *keep, double *len) {
    const i64 Ke = t->Ke, ldw = t->ldw, lines = t->d / 8 + 1 < 16 ? t->d / 8 + 1 : 16;
    memset(Acc, 0, 8 * t->size);
    for (i64 r0 = 0; r0 < m; r0 += 8) {
        const int mr = m - r0 < 8 ? m - r0 : 8; const double *x[8]; double nn[8], *e = keep ? keep + r0 * Ke : t->e;
        for (int r = 0; r < mr; r++) {
            x[r] = row(t, ix[r0 + r]);
            if (r0 + r + 16 < ahead) {
                const i32 f = ix[r0 + r + 16]; const double *q = t->X + (i64)f * t->d;
                for (i64 l = 0; l < lines; l++) PF(q + 8 * l);
                PF(t->tab + (Ke == 1 ? 8 : 2 * t->Kp) * (i64)f);
                if (t->n > 3000) {                           /* one number in each of these arrays is read or written for a row: ask for them in advance */
                    PF(t->sa + f); PF(t->so + f); PF(t->st + f); PF(t->n2 + f); PF(t->kn2 + f); PF(t->seen + f); PF(t->flag + f);
                    if (Ke > 1) { PF(t->bs + f); PF(t->mask + t->mw * f); PF(t->tab + 2 * t->Kp * (i64)f + t->Kp); }
                    if (t->nrare) PF(t->slot + f);
                }
            }
        }
        for (int r = mr; r < 8; r++) x[r] = t->zero;
        fwd_all_d(x, t->W, ldw, Ke, t->d, t->z);
        if (meet) { meet8(x, t->d, nn, t->sq, t->count); for (int r = 0; r < mr; r++) { len[r0 + r] = nn[r]; if (!t->seen[ix[r0 + r]]) t->n2sum += nn[r]; } }
        if (meet && t->lq && keep) for (int r = 0; r < mr; r++) {     /* while the rows are in the first cache */
            if (t->lth && !above(x[r], t->lth, t->d)) t->lq[r0 + r] = -1; else t->lv[r0 + r] = longest(x[r], t->d, t->lq + r0 + r);
        }
        if (Ke == 1) table2(t, ix + r0, mr, t->z, meet ? nn : NULL, e); else tableK(t, ix + r0, mr, t->z, meet ? nn : NULL, e);
        bwd_all_d(x, e, Ke, t->d, Acc, ldw);
    }
    if (ldw > t->d) for (i64 a = 0; a < Ke; a++) for (i64 j = t->d; j < ldw; j++) Acc[a * ldw + j] = 0;
    t->mul += (double)m * (Ke * (2.0 * t->d + 2) + (Ke == 1 ? 12 : 8 * Ke + 8) + (t->o.secant ? 6 * Ke : 0) + (meet ? t->lth ? 2 * t->d : t->d : 0)) + (meet ? 4.0 * t->d : 0);
}
/* y = H[x] */
static void product(T *t, const double *x, double *y) {
    const i64 d = t->d, K = t->K, ldw = t->ldw, K1 = K - 1;
    if (K == 2) { symv(t->H, ldw, ldw, x, y); for (i64 j = 0; j < ldw; j++) y[j] *= 2; t->mul += (double)d * d; return; }
    if (t->wide) {
        memset(y, 0, 8 * t->size);
        for (i64 q = 0; q < t->Pq; q++) if (t->used[q]) {
            double *u = t->rhs, *v = u + ldw, *ya = y + t->pq[2 * q] * ldw, *yc = y + t->pq[2 * q + 1] * ldw; const double *a = x + t->pq[2 * q] * ldw, *c = x + t->pq[2 * q + 1] * ldw;
            for (i64 j = 0; j < ldw; j++) u[j] = a[j] - c[j];
            symv(t->H + q * ldw * ldw, ldw, ldw, u, v);
            for (i64 j = 0; j < ldw; j++) { ya[j] += v[j]; yc[j] -= v[j]; }
            t->mul += (double)d * d;
        }
        return;
    }
    double *u = t->rhs, *v = u + t->nb; const double *last = x + K1 * ldw; double *yl = y + K1 * ldw;
    for (i64 a = 0; a < K1; a++) for (i64 j = 0; j < d; j++) u[a * d + j] = x[a * ldw + j] - last[j];
    symv(t->big, t->nb, t->nb, u, v); t->mul += (double)t->D * t->D;
    memset(yl, 0, 8 * ldw);
    for (i64 a = 0; a < K1; a++) for (i64 j = 0; j < d; j++) { const double w = v[a * d + j]; y[a * ldw + j] = w; yl[j] -= w; }
}
/* the same in single precision, for the inner iterations of the conjugate gradients */
static void product_s(T *t, const double *x, double *y) {
#ifndef EXACT
    const i64 d = t->d, K = t->K, ldw = t->ldw; float *u = t->us, *v = u + ldw, *Y = v + ldw;
    if (K == 2) { for (i64 j = 0; j < ldw; j++) u[j] = 2 * x[j]; symv_s(t->Hs, ldw, u, v); for (i64 j = 0; j < ldw; j++) y[j] = v[j]; t->mul += (double)d * d; return; }
    memset(Y, 0, 4 * t->size);
    for (i64 q = 0; q < t->Pq; q++) if (t->used[q]) {
        const i64 a = t->pq[2 * q] * ldw, c = t->pq[2 * q + 1] * ldw;
        for (i64 j = 0; j < ldw; j++) u[j] = x[a + j] - x[c + j];
        symv_s(t->Hs + q * ldw * ldw, ldw, u, v);
        for (i64 j = 0; j < ldw; j++) { Y[a + j] += v[j]; Y[c + j] -= v[j]; }
        t->mul += (double)d * d;
    }
    for (i64 j = 0; j < t->size; j++) y[j] = Y[j];
#endif
}
/* copies of the matrices in single precision, when the ridge is far above their rounding */
static void narrow(T *t) {
    t->single = 0;
#ifndef EXACT
    const i64 ldw = t->ldw, P = t->K == 2 ? 1 : t->Pq; double big = 0;
    for (i64 q = 0; q < P; q++) if (t->K == 2 || t->used[q]) for (i64 j = 0; j < t->d; j++) big = fmax(big, t->H[q * ldw * ldw + j * ldw + j]);
    if (!(big > 0 && t->ridge >= t->o.single * t->scale * big) || t->o.single <= 0) return;
    if (!t->Hs) { t->Hs = malloc(4 * P * ldw * ldw + 64); t->us = malloc(4 * (2 * ldw + t->size) + 64); }
    for (i64 q = 0; q < P; q++) if (t->K == 2 || t->used[q]) for (i64 i = 0; i < ldw; i++) {
        const double *h = t->H + (q * ldw + i) * ldw; float *o = t->Hs + (q * ldw + i) * ldw;
        for (i64 j = 0; j <= i; j += 8) _mm256_storeu_ps(o + j, from_pd(h + j));
    }
    t->single = 1;
#endif
}
static void gradient(T *t) {
    const i64 n = t->n, N = t->size, Ke = t->Ke, ldw = t->ldw; i64 b1, b2; double *A = t->A, *B = t->B, *g = t->g_, *G = t->G;
    TIC
    rows(t, &b1, &b2);
    TOC(S_ROWS)
    const int meet = t->first && b1; const i64 m = b1 + b2; double len[meet ? m : 1];
    const i64 before = t->nseen; const int col = meet && t->o.column; i32 lq[col ? b1 : 1]; double lv[col ? b1 : 1]; t->lq = col ? lq : NULL; t->lv = lv;
    double th[col ? t->d : 1]; const i64 rares = t->nrare; const i64 p0 = t->pos - b1;      /* place in the order of the first of these rows (first pass) */
    t->lth = col && !t->many && p0 >= HEAD ? th : NULL;      /* the thresholds will be at least these, whatever the rows of this step */
    if (t->lth) for (i64 j = 0; j < t->d; j++) th[j] = 16 * t->sq[j] / (t->sq_rows + m);
    read_rows(t, t->idx, b1, m, A, meet, meet ? t->e + 8 * Ke : NULL, len);
    if (b2) read_rows(t, t->idx + b1, b2, b2, B, meet, NULL, len + (meet ? b1 : 0));
    t->grads += m; const i64 nn = b1;
    if (meet) {
        t->sq_rows += m; data_moment(t);
        if (col) for (i64 j = 0; j < b1 && p0 + j < HEAD; j++) { t->hq[p0 + j] = lq[j]; t->hv[p0 + j] = lv[j]; }
        if (col) { rare(t, t->idx, b1, 0); t->many = 4 * (t->nrare - rares) > b1; }      /* many rare rows: the thresholds are not worth a test */
        const double lim = t->o.apart * t->n2sum / (before + b1); i64 far = 0;
        for (i64 j = 0; j < b1; j++) far += len[j] > lim;
        if (far && far < b1) {                               /* a row much longer than the mean speaks for itself only: its term goes from A to B */
            if (!b2) memset(B, 0, 8 * N);
            for (i64 j = 0; j < nn; j++) if (len[j] > lim) {
                const double *x = row(t, t->idx[j]), *e = t->e + 8 * Ke + (j / 8) * 8 * Ke + j % 8;
                for (i64 a = 0; a < Ke; a++) { const double c = e[8 * a]; double *p = A + a * ldw, *q = B + a * ldw; for (i64 k = 0; k < t->d; k++) { p[k] -= c * x[k]; q[k] += c * x[k]; } }
            }
            b1 -= far; b2 += far; t->left -= far; t->apart += far;
        }
    }
    TOC(S_READ)
    if (!t->haveG) {
        product(t, t->W, G);
        for (i64 j = 0; j < N; j += 4) ST(G + j, ADD(ADD(LD(t->Jbar + j), LD(G + j)), MUL(S1(t->lam), LD(t->W + j))));
        t->haveG = 1;
    }
    const v4 wa = S1((double)t->left / n / (b1 > 1 ? b1 : 1)), wn = S1(1.0 / n), c1 = S1(t->o.beta1), c2 = S1(1 - t->o.beta1);
    double *J = t->Jbar, *mm = t->m;
    for (i64 j = 0; j < N; j += 4) {
        const v4 a = LD(A + j), b = b2 ? LD(B + j) : Z0, G0 = LD(G + j), s = MUL(wn, ADD(a, b)), v = FM(wn, b, FM(wa, a, G0));
        ST(J + j, ADD(LD(J + j), s)); ST(G + j, ADD(G0, s));
        ST(mm + j, FM(c1, LD(mm + j), MUL(c2, v)));
    }
    (void)g; t->mul += 7.0 * Ke * t->d;
    t->left -= b1; t->t++;
    TOC(S_MODEL)
}

/* ---------------------------------------------------------------- second moment */
/* the numbers of siz above zero whose change has the sign asked, the `most` largest, in decreasing order: positions in id, returns how many */
static i64 largest(const real *siz, const real *chg, i64 E, i64 most, int down, u64 *id, double *work) {
    i64 k = 0, c = 0; const v4 s = S1(down ? -0.0 : 0.0);
    for (i64 j = 0; j < E; j += 4) { const v4 x = up4(siz + j); k += press(work + k, x, _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(x, Z0, _CMP_GT_OQ), _mm256_cmp_pd(_mm256_xor_pd(up4(chg + j), s), Z0, _CMP_GT_OQ)))); }
    const v4 cut = S1(k > most ? kth(work, k, most, work + k + 8) : 0);
    for (i64 j = 0; j < E; j += 4) {
        const v4 x = up4(siz + j);
        for (int b = _mm256_movemask_pd(_mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(x, Z0, _CMP_GT_OQ), _mm256_cmp_pd(x, cut, _CMP_GE_OQ)), _mm256_cmp_pd(_mm256_xor_pd(up4(chg + j), s), Z0, _CMP_GT_OQ))); b; b &= b - 1) id[c++] = j + __builtin_ctz(b);
    }
    /* sorted by the 40 upper bits of the size (relative precision 4e-9), the position below: E < 2^24, else by the size alone */
    if (E < (1 << 24)) { for (i64 i = 0; i < c; i++) { union { double d; u64 u; } v = {.d = siz[id[i]]}; id[i] = (~v.u & ~0xffffffull) | id[i]; } sort64(id, c); for (i64 i = 0; i < c; i++) id[i] &= 0xffffff; }
    else for (i64 h = c / 2; h > 0; h /= 2) for (i64 i = h; i < c; i++) { u64 v = id[i]; i64 j = i; for (; j >= h && siz[id[j - h]] < siz[v]; j -= h) id[j] = id[j - h]; id[j] = v; }
    return c < most ? c : most;
}

static void reserve(T *t, i64 m) {
    if (m <= t->cap) return;
    free(t->chg); free(t->siz); free(t->ch); free(t->pr); free(t->wk);
    t->cap = m + m / 2 + 16; const i64 e = 8 * (t->cap * t->Pp + 8);
    t->chg = aligned_alloc(64, (e * sizeof(real) / 8 + 127) / 64 * 64); t->siz = aligned_alloc(64, (e * sizeof(real) / 8 + 127) / 64 * 64); t->ch = aligned_alloc(64, (e + 63) / 64 * 64);
    t->pr = aligned_alloc(64, (e + 63) / 64 * 64); t->wk = aligned_alloc(64, (4 * e + 1024 + 63) / 64 * 64);
}
/* H follows the last visits of the rows read since the last call */
static void pay(T *t) {
    const i64 m = t->nwait, K = t->K, Pp = t->Pp, Pq = t->Pq, n = t->n; i32 *id = t->wait; i64 cnt = 0, gone = 0;      /* gone: weights that vanish */
    TIC
    if (t->g) qsort(id, m, 4, cmp32);
    reserve(t, m);
    real *chg = t->chg, *siz = t->siz; const RV tol = RS(t->o.tol), tiny = RS(TINY);
    for (i64 j = 0; j < m; j++) t->flag[id[j]] &= ~1;
    if (K == 2) {
        real none[8] = {0};
        for (i64 j = 0; j < m; j += RL) {
            real *r[RL]; RV v[8];
            for (int i = 0; i < RL; i++) { r[i] = j + i < m ? t->tab + 8 * (i64)id[j + i] : none; if (j + i + 16 < m) PF(t->tab + 8 * (i64)id[j + i + 16]); }
            rows_in(r, v);                                   /* U = v[3], c = v[4], |x|^2 = v[6] */
            const RV x = R(andnot)(R(cmp)(v[4], tiny, _CMP_LT_OQ), v[4]), c = R(sub)(x, v[3]);
            RV z = R(mul)(rabs(c), v[6]);
            z = R(andnot)(R(and)(R(cmp)(z, R(mul)(R(mul)(tol, x), v[6]), _CMP_LE_OQ), R(cmp)(x, RZ, _CMP_GT_OQ)), z);
            const RV on = R(cmp)(z, RZ, _CMP_GT_OQ);
            R(storeu)(chg + j, R(and)(on, c)); R(storeu)(siz + j, z); cnt += __builtin_popcount(R(movemask)(on)); gone += R(movemask)(R(and)(on, R(cmp)(x, RZ, _CMP_EQ_OQ))) != 0;
        }
    } else for (i64 j = 0; j < m; j++) {
        const real *p = t->flag[id[j]] & 4 ? t->TQ + t->Kp * (i64)id[j] : t->tab + 2 * t->Kp * (i64)id[j]; const RV n2 = RS(t->n2[id[j]]); real *w = chg + j * Pp, *s = siz + j * Pp; u64 any = 0;
        if (j + 2 < m) for (i64 a = 0; a < K; a += 64 / sizeof(real)) PF(t->tab + 2 * t->Kp * (i64)id[j + 2] + a);
        for (i64 b = 0; b < t->mw; b++) any |= t->mask[t->mw * id[j] + b];
        const real *U = any ? t->TU + Pp * (i64)id[j] : t->none;                        /* most rows have no weight yet: their memory is not touched */
        for (i64 a = 0, u = 0; a < K - 1; a++) { const RV pa = RS(p[a]); for (i64 c = 0; c < K - 1 - a; c += RL) R(storeu)(w + u + c, R(mul)(pa, R(loadu)(p + a + 1 + c))); u += K - 1 - a; }   /* writes beyond the end of a are corrected by a + 1 */
        for (i64 u = Pq; u < Pp; u++) w[u] = 0;
        for (i64 u = 0; u < Pp; u += RL) {
            RV x = R(loadu)(w + u); x = R(andnot)(R(cmp)(x, tiny, _CMP_LT_OQ), x);
            RV c = R(sub)(x, R(loadu)(U + u)), z = R(mul)(rabs(c), n2);
            z = R(andnot)(R(and)(R(cmp)(z, R(mul)(R(mul)(tol, x), n2), _CMP_LE_OQ), R(cmp)(x, RZ, _CMP_GT_OQ)), z); const RV on = R(cmp)(z, RZ, _CMP_GT_OQ);
            R(storeu)(w + u, R(and)(on, c)); R(storeu)(s + u, z); cnt += __builtin_popcount(R(movemask)(on)); gone += R(movemask)(R(and)(on, R(cmp)(x, RZ, _CMP_EQ_OQ))) != 0;
        }
    }
    t->nwait = 0; t->npay++; t->mul += 3.0 * m * Pq;
    const double budget = t->share * m; const i64 E = K == 2 ? ROUNDR(m) : m * Pp;
    if (cnt > budget) {
        if (t->first) {                                      /* a draw without bias: probability min(1, size / th), th such that the expected number is the budget */
            double th = t->th > 0 ? t->th : 1e30; i64 prev = -1;     /* starts from the last threshold; the solution is unique */
            for (int it = 0; ; it++) {
                const RV T_ = RS(th); RV s = RZ, s_ = RZ; i64 above = 0; double sum = 0;
                for (i64 j = 0; j < E; j += 512) {
                    s = RZ; const i64 top = j + 512 < E ? j + 512 : E;
                    for (i64 i = j; i < top; i += RL) { RV x = R(loadu)(siz + i), o = R(cmp)(x, T_, _CMP_GT_OQ); above += __builtin_popcount(R(movemask)(o)); s = R(add)(s, R(andnot)(o, x)); }
                    sum += rsum(s);
                }
                (void)s_;
                if (above == prev || it > 200) break;
                if (above >= budget) { th = th * 4; prev = -1; continue; }
                prev = above; th = sum / (budget - above);
            }
            t->th = th;
            if (t->g) for (i64 j = 0; j < m; j++) for (i64 u = 0; u < Pq; u++) {
                const double c = chg[j * Pp + u], U = K == 2 ? t->tab[8 * (i64)id[j] + 3] : t->TU[Pp * (i64)id[j] + u], r = unif(t); double pr = fmin(1, siz[j * Pp + u] / th);
                if (c < 0 && U > 0) pr = fmax(pr, -c / U);
                chg[j * Pp + u] = r >= pr ? 0 : c < 0 && U > 0 && c / pr <= -U * (1 - 1e-6) ? -U : c / pr;      /* a weight that vanishes is zero, not a rounding */
            } else {
                __m256i st[4]; for (int i = 0; i < 4; i++) st[i] = _mm256_loadu_si256((__m256i *)t->rng + i);
                const RV it = RS(1 / th);
                for (i64 j = 0; j < E; j += RL) {
                    const RV s = R(loadu)(siz + j);
                    if (!R(movemask)(R(cmp)(s, RZ, _CMP_GT_OQ))) continue;
                    RV c = R(loadu)(chg + j), pr = R(min)(RS(1), R(mul)(s, it)), ne = RZ, u = RZ;
                    if (R(movemask)(c)) {                    /* decreases: the weight must stay nonnegative */
                        real U[RL]; for (int i = 0; i < RL; i++) U[i] = K == 2 ? (j + i < m ? t->tab[8 * (i64)id[j + i] + 3] : 0) : t->TU[Pp * (i64)id[j / Pp] + j % Pp + i];
                        u = R(loadu)(U); ne = R(and)(R(cmp)(c, RZ, _CMP_LT_OQ), R(cmp)(u, RZ, _CMP_GT_OQ));
                        pr = R(blendv)(pr, R(max)(pr, R(div)(R(sub)(RZ, c), R(max)(u, RS(1e-30)))), ne);
                    }
                    const RV on = R(cmp)(unifr(st), pr, _CMP_LT_OQ);
                    if (!R(movemask)(on)) { R(storeu)(chg + j, RZ); continue; }
                    c = R(div)(c, R(max)(pr, RS(1e-30))); u = R(sub)(RZ, u);
                    c = R(blendv)(c, u, R(and)(ne, R(cmp)(c, R(mul)(u, RS(1 - 1e-6)), _CMP_LE_OQ)));      /* a weight that vanishes is zero, not a rounding */
                    R(storeu)(chg + j, R(and)(on, c));
                }
                for (int i = 0; i < 4; i++) _mm256_storeu_si256((__m256i *)t->rng + i, st[i]);
            }
        } else {                                             /* the largest changes, but H keeps `mass` x lr times the curvature of the rows; weights that vanish: always */
            const i64 most = (i64)fmax(1, rint(budget)); i64 k0 = 0; double *wk = t->wk;
            for (i64 j = 0; j < E; j += 4) { const v4 x = up4(siz + j); k0 += press(wk + k0, x, _mm256_movemask_pd(_mm256_cmp_pd(x, Z0, _CMP_GT_OQ))); }
            const double cut = kth(wk, k0, most, wk + k0 + 8), have = t->trH * n; const v4 cu = S1(cut);
            v4 sk = Z0, sum = Z0; for (i64 i = 0; i < n; i += 4) sk = ADD(sk, up4(t->kn2 + i));
            const double least = fmin(1, t->o.mass * t->lr) * 0.5 * hsum(sk);
            u64 *back = NULL; double *bv = NULL; i64 nb = 0;
            if (gone) {                                      /* they change in every case: set aside, and put back below */
                back = malloc(16 * E); bv = (double *)back + E;
                for (i64 j = 0; j < E; j++) if (chg[j] < 0) {
                    const real *p = K > 2 && t->flag[id[j / Pp]] & 4 ? t->TQ + t->Kp * (i64)id[j / Pp] : t->tab + (K == 2 ? 8 : 2 * t->Kp) * (i64)id[j / Pp]; const i64 u = j % Pp;
                    if ((K == 2 ? p[4] : p[t->pq[2 * u]] * p[t->pq[2 * u + 1]]) < (real)TINY) { back[nb] = j; bv[nb++] = chg[j]; }
                }
            }
            for (i64 j = 0; j < E; j += 4) { const v4 x = up4(siz + j); sum = ADD(sum, _mm256_and_pd(_mm256_cmp_pd(x, cu, _CMP_GE_OQ), _mm256_or_pd(x, _mm256_and_pd(up4(chg + j), S1(-0.0))))); }
            if (have + hsum(sum) >= least) for (i64 j = 0; j < E; j += RL) R(storeu)(chg + j, R(and)(R(cmp)(R(loadu)(siz + j), RS(cut), _CMP_GE_OQ), R(loadu)(chg + j)));
            else {
                u64 *up = (u64 *)t->ch, *dn = (u64 *)t->pr; const i64 nu = largest(siz, chg, E, most, 0, up, t->wk), nd = largest(siz, chg, E, most, 1, dn, t->wk);
                /* the largest number j of decreases such that H keeps enough: the sum kept falls when j grows */
                double keep = have; i64 a = nu, j = most - nu > 0 ? most - nu : 0; if (j > nd) j = nd;
                for (i64 i = 0; i < a; i++) keep += siz[up[i]];
                for (i64 i = 0; i < j; i++) keep -= siz[dn[i]];
                if (keep >= least) while (j < nd && j < most) {
                    double v = keep - siz[dn[j]]; const i64 a2 = most - j - 1 < nu ? most - j - 1 : nu;
                    if (a2 < a) v -= siz[up[a - 1]];
                    if (v < least) break;
                    keep = v; j++; a = a2;
                } else while (j > 0 && keep < least) keep += siz[dn[--j]];
                double *kp = t->wk; for (i64 i = 0; i < a; i++) kp[i] = chg[up[i]]; for (i64 i = 0; i < j; i++) kp[a + i] = chg[dn[i]];
                memset(chg, 0, sizeof(real) * E);
                for (i64 i = 0; i < a; i++) chg[up[i]] = kp[i]; for (i64 i = 0; i < j; i++) chg[dn[i]] = kp[a + i];
                t->balanced++;
            }
            for (i64 i = 0; i < nb; i++) chg[back[i]] = bv[i];
            free(back);
        }
    }
    TOC(S_PAY)
    /* H, the table and its mean */
    const double wn = 1.0 / n; i64 k = 0; const double *x[8];
    if (K == 2) {
        i32 *who = t->pr; double *w = t->ch, *c = t->wk;
        for (i64 j = 0; j < m; j++) if (chg[j] != 0) { real *r = t->tab + 8 * (i64)id[j]; const real U = r[3] + chg[j]; const double v = wn * ((double)U - r[3]); who[k] = id[j]; w[k] = v; c[k] = -v * r[2]; t->trH += v * r[6]; r[3] = U; k++; }
        if (!k) return;
        for (i64 j = 0; j < k; j += 8) {
            double cc[8] = {0}; for (int r = 0; r < 8; r++) { x[r] = j + r < k ? row(t, who[j + r]) : t->zero; if (j + r < k) cc[r] = c[j + r]; }
            bwd81_d(x, cc, t->d, t->Jbar);
        }
        gram(t, t->H, t->ldw, k, who, w);
    } else {
        const i64 d = t->d, ldw = t->ldw; i64 *start = calloc(Pq + 2, 8), total = 0; i32 *who = t->pr; double *w = t->ch, cc[8 * K]; int f = 0;
        memset(cc, 0, sizeof cc);
        for (i64 j = 0; j < m; j++) {                        /* first reading: the numbers by pair, the weights, the mean of the table */
            const i32 i = id[j]; real *c = chg + j * Pp, *U = t->TU + Pp * (i64)i; const real *L = t->tab + 2 * t->Kp * (i64)i + t->Kp; u64 *mk = t->mask + t->mw * i; int any = 0;
            for (i64 u = 0; u < Pp; u += RL) for (int b = R(movemask)(R(cmp)(R(loadu)(c + u), RZ, _CMP_NEQ_OQ)); b; b &= b - 1) {
                const i64 q = u + __builtin_ctz(b); const i32 a = t->pq[2 * q], e = t->pq[2 * q + 1]; const real Un = U[q] + c[q]; c[q] = Un - U[q]; const double s = wn * c[q] * (L[a] - L[e]);
                start[q + 2]++; total++; any = 1; cc[8 * a + f] -= s; cc[8 * e + f] += s; t->trH += wn * c[q] * t->n2[i];
                U[q] = Un; if (Un != 0) mk[q >> 6] |= 1ull << (q & 63); else mk[q >> 6] &= ~(1ull << (q & 63));
            }
            if (any) x[f++] = row(t, i);
            if (f == 8 || (j == m - 1 && f)) { for (; f < 8; f++) x[f] = t->zero; bwd_all_d(x, cc, K, d, t->Jbar, ldw); memset(cc, 0, sizeof cc); f = 0; }
        }
        k = total;
        if (!k) { free(start); return; }
        for (i64 q = 0; q < Pq; q++) start[q + 2] += start[q + 1];
        for (i64 j = 0; j < m; j++) for (i64 u = 0; u < Pp; u += RL) for (int b = R(movemask)(R(cmp)(R(loadu)(chg + j * Pp + u), RZ, _CMP_NEQ_OQ)); b; b &= b - 1) {
            const i64 q = u + __builtin_ctz(b), s = start[q + 1]++; who[s] = id[j]; w[s] = wn * chg[j * Pp + q];
        }
        for (i64 q = 0; q < Pq; q++) {
            const i64 s = start[q], c = start[q + 1] - s;
            if (!c) continue;
            t->used[q] = 1;
            if (t->wide) { gram(t, t->H + q * ldw * ldw, ldw, c, who + s, w + s); continue; }
            double *M = t->tmpH; const i64 a = t->pq[2 * q], e = t->pq[2 * q + 1], nb = t->nb;
            memset(M, 0, 8 * ldw * ldw); gram(t, M, ldw, c, who + s, w + s);
            for (i64 i = 0; i < d; i++) for (i64 j = i + 1; j < d; j++) M[i * ldw + j] = M[j * ldw + i];
#define ADDBLOCK(A_, C_, OP) for (i64 i = 0; i < d; i++) { double *v = t->big + ((A_) * d + i) * nb + (C_) * d; const double *o = M + i * ldw; for (i64 j = 0; j < d; j++) v[j] OP o[j]; }
            ADDBLOCK(a, a, +=)
            if (e < K - 1) { ADDBLOCK(e, e, +=) ADDBLOCK(e, a, -=) ADDBLOCK(a, e, -=) }
        }
        free(start);
    }
    if (t->ldw > t->d) for (i64 a = 0; a < t->Ke; a++) for (i64 j = t->d; j < t->ldw; j++) t->Jbar[a * t->ldw + j] = 0;
    t->paid += k; t->haveG = 0; t->mul += 2.0 * k * t->d;
    TOC(S_GRAM)
}
static int factorize(T *t) {
    const i64 K = t->K, d = t->d, nb = t->nb, ldw = t->ldw; double *M = t->mat;
    static const double extra[4] = {0, 1e-10, 1e-8, 1e-6}; double trS = t->mean2;
    for (i64 j = 0; j < d; j++) trS += t->add[j];
    memcpy(t->addf, t->add, 8 * ldw);
    for (int tr = 0; tr < 4; tr++) {
        const double ridge = t->ridge + extra[tr] * (2 * t->scale * t->trH + (K - 1) * t->prior * trS) / t->D;
        /* row a d + i of the matrix (K = 2: a = 0), lower triangle: scale H + (I - 11^T / K) (prior S + ridge) */
        const double in = K == 2 ? 1 : 1 - 1.0 / K, out = -1.0 / K, sc = K == 2 ? 2 * t->scale : t->scale, *H = K == 2 ? t->H : t->big; double big = 0;
#ifndef EXACT
        for (i64 a = 0; a < (K == 2 ? 1 : K - 1); a++) for (i64 i = 0; i < d; i++) big = fmax(big, sc * H[(a * d + i) * (nb + 1)] + in * (ridge + t->prior * (t->add[i] + t->Sig[i * (ldw + 1)])));
#endif
        t->single = ridge >= t->o.single * big && big > 0;   /* single precision only if the smallest eigenvalue is far above its rounding */
        double o[nb + 8]; float *Ms = (float *)M; const v4 s_ = S1(sc);
        for (i64 i = 0; i < nb; i++) {
            const double *h = H + i * nb; const i64 a = i / d, q = i % d;
            for (i64 j = 0; j <= i; j += 4) ST(o + j, MUL(s_, LD(h + j)));
            if (i < t->D) {
                const double *restrict S = t->Sig + q * ldw;
                if (t->prior != 0) for (i64 c = 0; c <= a; c++) { const double fp = (a == c ? in : out) * t->prior; double *restrict v = o + c * d; const i64 to = a == c ? q + 1 : d; for (i64 j = 0; j < to; j++) v[j] += fp * S[j]; }
                for (i64 c = 0; c <= a; c++) o[c * d + q] += (a == c ? in : out) * (ridge + t->prior * t->add[q]);
            } else o[i] += 1;
            if (t->single) for (i64 j = 0; j <= i; j += 4) _mm_storeu_ps(Ms + i * nb + j, _mm256_cvtpd_ps(LD(o + j)));
            else for (i64 j = 0; j <= i; j += 4) ST(M + i * nb + j, LD(o + j));
        }
        t->nfac++; t->mul += (double)t->D * t->D * (t->D / 6.0 + (t->prior != 0 ? 1 : 0.5));
#ifndef EXACT
        if (t->single) { if (chol_s(Ms, nb, (float *)t->dinv)) continue; t->exactG = extra[tr] == 0; return 0; }
#endif
        if (!chol(M, nb, nb, t->dinv, t->potrf, (i64)t->o.own_chol)) { t->exactG = extra[tr] == 0; return 0; }
    }
    return 1;
}
static void second_moment(T *t) {
    const i64 u = t->t - 1; const double n = t->n, N = t->nseen;
    if (u < t->next_refresh) return;
    pay(t);
    TIC
    if (t->first) {
        double trS = t->mean2; for (i64 j = 0; j < t->d; j++) trS += t->add[j];
        const double w = t->D / (t->D + N);
        t->scale = (1 - w) * n / N; t->ridge = fmax(t->lam, t->o.guard * t->mean2 / t->d / N); t->prior = w * n / N * 2 * t->trH / ((t->K - 1) * trS);
    } else { t->scale = 1; t->ridge = t->lam; t->prior = 0; }
    if (t->wide) { t->haveM = 0; t->exactG = 1; narrow(t); } else factorize(t);
    i64 wait = u > 1 ? u : 1; if (wait > t->refresh) wait = t->refresh;
    if (t->first && t->o.grow > 0 && wait < (i64)(t->o.grow * u)) wait = (i64)(t->o.grow * u);
    t->next_refresh = u + wait;
    TOC(S_FACTOR)
}

/* ---------------------------------------------------------------- the solve when D is large: conjugate gradients */
static double dot(const double *a, const double *b, i64 n) { v4 s = Z0, r = Z0; for (i64 j = 0; j < n; j += 8) { s = FM(LD(a + j), LD(b + j), s); r = FM(LD(a + j + 4), LD(b + j + 4), r); } return hsum(ADD(s, r)); }
static void center(T *t, double *y) {
    if (t->K == 2) return;
    for (i64 j = 0; j < t->ldw; j += 4) { v4 s = Z0; for (i64 a = 0; a < t->K; a++) s = ADD(s, LD(y + a * t->ldw + j)); s = MUL(s, S1(1.0 / t->K)); for (i64 a = 0; a < t->K; a++) ST(y + a * t->ldw + j, SUB(LD(y + a * t->ldw + j), s)); }
}
static void timesS(T *t, const double *x, double *y, const double *add) {
    for (i64 a = 0; a < t->Ke; a++) { const double *v = x + a * t->ldw; double *w = y + a * t->ldw; symv(t->Sig, t->ldw, t->ldw, v, w); if (add) for (i64 j = 0; j < t->ldw; j++) w[j] += add[j] * v[j]; }
    t->mul += (double)t->Ke * t->d * t->d;
}
/* y = scale H[x] + prior x S;  hx = H[x] */
static void apply(T *t, const double *x, double *y, double *hx) {
    if (t->single) product_s(t, x, hx); else product(t, x, hx);
    if (t->prior != 0) { timesS(t, x, y, t->add); for (i64 j = 0; j < t->size; j++) y[j] = t->scale * hx[j] + t->prior * y[j]; }
    else for (i64 j = 0; j < t->size; j++) y[j] = t->scale * hx[j];
}
static void renew(T *t) {
    const i64 K = t->K, d = t->d, ldw = t->ldw, blocks = K == 2 ? 1 : K; const double f = t->prior * (K - 1.0) / K;
    t->inv_single = 0;
#ifndef EXACT
    if (t->single && ldw <= 1024) {
        int bad = 0;
        if (!t->invs) { t->invs = malloc(4 * blocks * ldw * ldw + 64); t->idis = malloc(4 * blocks * ldw + 64); }
        for (i64 k = 0; k < blocks && !bad; k++) {
            float *M = t->invs + k * ldw * ldw;
            for (i64 i = 0; i < ldw; i++) {
                float *o = M + i * ldw; const double *S = t->Sig + i * ldw;
                for (i64 j = 0; j <= i; j += 8) R(storeu)(o + j, f != 0 ? R(mul)(RS(f), from_pd(S + j)) : RZ);
                for (i64 q = 0; q < t->Pq; q++) if (K == 2 || (t->used[q] && (t->pq[2 * q] == k || t->pq[2 * q + 1] == k))) {
                    const RV s = RS(t->scale); const float *h = t->Hs + (q * ldw + i) * ldw;
                    for (i64 j = 0; j <= i; j += 8) R(storeu)(o + j, R(fmadd)(s, R(loadu)(h + j), R(loadu)(o + j)));
                }
                o[i] = i < d ? o[i] + (f != 0 ? f * t->add[i] : 0) + t->ridge : 1;
            }
            t->mul += (double)d * d * d / 6;
            bad = chol_s(M, ldw, t->idis + k * ldw);
        }
        if (!bad) { t->inv_single = t->haveinv = 1; t->age = 0; t->fresh_steps = -1; t->renewals++; return; }
    }
#endif
    if (!t->inv) { t->inv = zeros(8 * blocks * ldw * ldw); t->idi = zeros(8 * blocks * ldw); }
    for (i64 k = 0; k < blocks; k++) for (double extra = 1e-13; ; extra *= 100) {
        double *M = t->inv + k * ldw * ldw, tr = 0;
        for (i64 i = 0; i < ldw; i++) { double *o = M + i * ldw; const double *S = t->Sig + i * ldw; if (f != 0) for (i64 j = 0; j <= i; j++) o[j] = f * S[j]; else memset(o, 0, 8 * (i + 1)); if (f != 0) o[i] += f * t->add[i]; }
        for (i64 q = 0; q < t->Pq; q++) if ((K == 2 || t->used[q]) && (K == 2 || t->pq[2 * q] == k || t->pq[2 * q + 1] == k)) {
            const v4 s = S1(t->scale); const double *H = t->H + q * ldw * ldw;
            for (i64 i = 0; i < ldw; i++) { double *o = M + i * ldw; const double *h = H + i * ldw; for (i64 j = 0; j <= i; j += 4) ST(o + j, FM(s, LD(h + j), LD(o + j))); }
        }
        for (i64 i = 0; i < d; i++) tr += M[i * ldw + i];
        for (i64 i = 0; i < d; i++) M[i * ldw + i] += t->ridge + extra * tr;
        for (i64 i = d; i < ldw; i++) M[i * ldw + i] = 1;
        t->mul += (double)d * d * d / 6;
        if (!chol(M, ldw, ldw, t->idi + k * ldw, t->potrf, (i64)t->o.own_chol)) break;
    }
    t->haveinv = 1; t->age = 0; t->fresh_steps = -1; t->renewals++;
}
static void precondition(T *t, const double *q, double *y) {
    memcpy(y, q, 8 * t->size);
#ifndef EXACT
    if (t->inv_single) for (i64 k = 0; k < t->Ke; k++) solve_s(t->invs + k * t->ldw * t->ldw, t->ldw, t->idis + k * t->ldw, y + k * t->ldw);
    else
#endif
    for (i64 k = 0; k < t->Ke; k++) solve(t->inv + k * t->ldw * t->ldw, t->ldw, t->ldw, t->idi + k * t->ldw, y + k * t->ldw);
    center(t, y); t->mul += (double)t->Ke * t->d * t->d;
}
static void cg(T *t, double f) {                             /* x: (matrix of the step) x = f m */
    const i64 N = t->size; const double ridge = t->ridge, loose = fmin(t->o.cg_loose, t->o.cg_tol / t->lr), goal = loose * loose; double *x = t->x, *Mx = t->Mx, *Hx = t->Hx, *q = t->q, *u = t->u, *rhs = t->g_, rz = 0;
    for (i64 j = 0; j < N; j++) rhs[j] = f * t->m[j];
    center(t, rhs);
    if (!t->haveinv) renew(t);
    if (!t->haveM) { apply(t, x, Mx, Hx); t->haveM = 1; }
    for (i64 j = 0; j < N; j++) q[j] = rhs[j] - Mx[j] - ridge * x[j];
    i64 steps = 0, k = 0; int done = 0;
    while (!done) {
        double before = 0; k = 0;
        for (;;) {
            precondition(t, q, t->yy); rz = dot(q, t->yy, N);
            done = rz <= goal * dot(rhs, x, N) || steps >= t->o.cg_most;
            if (done || (t->fresh_steps >= 0 && t->age + k - t->fresh_steps > t->renew_at)) break;
            const double be = before > 0 ? rz / before : 0; for (i64 j = 0; j < N; j++) u[j] = t->yy[j] + be * u[j];
            apply(t, u, t->Mu, t->Hu);
            const double cv = dot(u, t->Mu, N) + ridge * dot(u, u, N);
            if (!(cv > 0)) { done = 1; break; }
            const double a = rz / cv;
            for (i64 j = 0; j < N; j++) { x[j] += a * u[j]; Mx[j] += a * t->Mu[j]; Hx[j] += a * t->Hu[j]; q[j] -= a * (t->Mu[j] + ridge * u[j]); }
            before = rz; steps++; k++; t->mul += 9.0 * t->Ke * t->d;
        }
        if (!done) renew(t);
    }
    if (t->fresh_steps < 0) t->fresh_steps = k > 1 ? k : 1;
    t->age += k > t->fresh_steps ? k - t->fresh_steps : 0;
    center(t, x);
    t->cg_steps += steps; t->cg_solves++; if (steps > t->cg_worst) t->cg_worst = steps;
}

/* ---------------------------------------------------------------- the step */
static void solved(T *t, double *x) {
#ifndef EXACT
    if (t->single) { solve_s((const float *)t->mat, t->nb, (float *)t->dinv, x); return; }
#endif
    solve(t->mat, t->nb, t->nb, t->dinv, x);
}
static void step(T *t) {
    const i64 K = t->K, Ke = t->Ke, ldw = t->ldw, d = t->d, N = t->size; double *n_ = t->Nx, *NS = t->NS, *W = t->W, *G = t->G; const double tt = t->t;
    TIC
    double eta = t->lr; if (t->first) eta = fmax(eta, fmin(1, t->o.first / (tt + 2.0 * t->D / t->b)));
    t->pb1 *= t->o.beta1; const double f = 1 / (1 - t->pb1);
    if (t->wide) { cg(t, f); n_ = t->x; }
    else if (K == 2) { for (i64 j = 0; j < ldw; j++) n_[j] = f * t->m[j]; solved(t, n_); t->mul += (double)d * d; }
    else {
        double *r = t->rhs, *mean = r + t->nb; const double ik = 1.0 / K;
        for (i64 a = 0; a < K - 1; a++) for (i64 j = 0; j < d; j++) r[a * d + j] = f * t->m[a * ldw + j];
        for (i64 j = t->D; j < t->nb; j++) r[j] = 0;
        solved(t, r); t->mul += (double)t->D * t->D;
        for (i64 j = 0; j < d; j++) mean[j] = 0;
        for (i64 a = 0; a < K - 1; a++) for (i64 j = 0; j < d; j++) mean[j] += r[a * d + j];
        for (i64 a = 0; a < K - 1; a++) for (i64 j = 0; j < d; j++) n_[a * ldw + j] = r[a * d + j] - ik * mean[j];
        for (i64 j = 0; j < d; j++) n_[(K - 1) * ldw + j] = -ik * mean[j];
    }
    TOC(S_SOLVE)
    timesS(t, n_, NS, NULL);                                 /* N Sigma; the diagonal part of S is added below */
    double len = 0;
    for (i64 a = 0; a < Ke; a++) {
        v4 s = Z0; for (i64 j = 0; j < ldw; j += 4) { v4 v = LD(n_ + a * ldw + j); s = FM(v, FM(LD(t->add + j), v, LD(NS + a * ldw + j)), s); }
        len += (Ke == 1 ? 1 : t->psum[a] / t->nseen) * hsum(s);
    }
    len = eta * sqrt(fmax(2 * len, 0));
    const double most = fmin(1, fmax(t->limit, t->first ? t->o.start / tt : 0));
    if (len > most) { eta *= most / len; len = most; t->short_++; }
    t->travel += len; t->speed = 0.7 * t->speed + 0.3 * len;
    if (t->haveG) {
        if (t->wide) for (i64 j = 0; j < N; j++) G[j] -= eta * (t->Hx[j] + t->lam * n_[j]);
        else if (!t->exactG) t->haveG = 0;
        else {                                               /* H[N] from the equation of the step */
            const v4 is = S1(1 / t->scale), ff = S1(f), pr = S1(t->prior), ri = S1(t->ridge), la = S1(t->lam), et = S1(eta);
            for (i64 a = 0; a < Ke; a++) for (i64 j = 0; j < ldw; j += 4) {
                const i64 q = a * ldw + j; const v4 v = LD(n_ + q);
                const v4 h = MUL(is, SUB(SUB(MUL(ff, LD(t->m + q)), MUL(pr, FM(LD(t->addf + j), v, LD(NS + q)))), MUL(ri, v)));
                ST(G + q, _mm256_fnmadd_pd(et, FM(la, v, h), LD(G + q)));
            }
        }
    }
    if (t->o.column) for (i64 j = 0; j < d; j++) {           /* largest change of a difference of two logits per unit of the column */
        double hi = n_[j], lo = Ke == 1 ? -hi : hi; for (i64 a = 1; a < Ke; a++) { hi = fmax(hi, n_[a * ldw + j]); lo = fmin(lo, n_[a * ldw + j]); }
        t->Pc[j] += eta * fabs(hi - lo);
    }
    const v4 et = S1(eta);
    for (i64 j = 0; j < N; j += 4) ST(W + j, _mm256_fnmadd_pd(et, LD(n_ + j), LD(W + j)));
    t->mul += 10.0 * Ke * d;
    TOC(S_STEP)
}

/* ---------------------------------------------------------------- the run */
static void drop(T *t, char *arena) {
    void *v[] = {t->chg, t->siz, t->ch, t->pr, t->wk, t->inv, t->idi};
    free(t->Hs); free(t->us); free(t->invs); free(t->idis);
    for (int i = 0; i < 7; i++) free(v[i]);
    if (t->mapped) munmap(arena, t->mapped); else free(arena);
    free(t);
}
static void *mem(char **p, i64 bytes) { void *q = *p; *p += (bytes + 127) / 64 * 64; return q; }
static T *make(const ct_args *A, char **arena) {
    T *t = calloc(1, sizeof(T)); const i64 n = t->n = A->n, d = t->d = A->d, K = t->K = A->K; opt_t *o = &t->o;
    t->X = A->X; t->y = A->y; t->lam = A->lam; t->lr = A->lr; *o = A->o; t->g = A->g; t->potrf = (potrf_t)A->dpotrf; t->prof = A->prof;
    const i64 Ke = t->Ke = K == 2 ? 1 : K, ldw = t->ldw = ROUND8(d), b = t->b = A->b, D = t->D = (K - 1) * d, size = t->size = Ke * ldw;
    t->Pq = K * (K - 1) / 2; t->Pp = K == 2 ? 1 : ROUNDR(t->Pq); t->Kp = ROUNDR(K + 1); t->mw = (t->Pq + 63) / 64; t->wide = D > o->d_cholesky; t->nb = K == 2 ? ldw : ROUND8(D);
    const i64 nr = n + 16, two = K == 2, mm = b + (i64)(o->again * b) + (i64)(o->lng * b) + 32, hh = t->wide && !two ? t->Pq * ldw * ldw : two ? ldw * ldw : 0;
    const i64 bigs = !t->wide && !two ? t->nb * t->nb : 0, mats = t->wide ? 0 : t->nb * t->nb, rh = 2 * (t->nb > ldw ? t->nb : ldw) + 16, cgs = t->wide ? size : 0;
    /* one piece of memory, zero */
    i64 bytes = sizeof(real) * (n * (two ? 8 : 2 * t->Kp) + (two ? 0 : n * t->Pp + nr + 17 * t->Kp + t->Pp + (t->o.secant ? n * t->Kp : 0)) + 3 * nr) + (t->o.column ? (12 + 3 * sizeof(real)) * nr + 24 * ldw + 2048 : 0) + 8 * (nr / 16 + 2 + 11 * size + hh + bigs + mats + 2 * t->nb + ldw * ldw * 2 + 5 * ldw + rh + K + ldw * 11 + (2 * GR * ldw) + (Ke + 1) * (mm + 40) + 10 * cgs)
        + 3 * sizeof(real) * nr + 3 * nr + 4 * (4 * nr + 2 * mm + 2 * t->Pq + 16) + (two ? 0 : 8 * n * t->mw) + t->Pq + sizeof(real) * nr + 128 * 80;
    char *p; t->bytes = bytes; t->mapped = bytes >= (1 << 20) ? (bytes + (1 << 21) - 1) >> 21 << 21 : 0;
    if (t->mapped) { p = mmap(NULL, t->mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) abort(); madvise(p, t->mapped, MADV_HUGEPAGE); }
    else { if (posix_memalign((void **)&p, 64, bytes)) abort(); memset(p, 0, bytes); }
    *arena = p;
    t->tab = mem(&p, sizeof(real) * n * (two ? 8 : 2 * t->Kp)); if (!two) { t->TU = mem(&p, sizeof(real) * n * t->Pp); t->mask = mem(&p, 8 * n * t->mw); t->bs = mem(&p, sizeof(real) * nr); t->rowP = mem(&p, 16 * sizeof(real) * t->Kp); t->none = mem(&p, sizeof(real) * t->Pp); t->old = mem(&p, sizeof(real) * t->Kp); if (t->o.secant) t->TQ = mem(&p, sizeof(real) * n * t->Kp); }
    t->n2 = mem(&p, sizeof(real) * nr); t->kn2 = mem(&p, sizeof(real) * nr); t->law = mem(&p, sizeof(real) * nr); t->cum = mem(&p, 8 * (nr / 16 + 2));
    t->sa = mem(&p, sizeof(real) * nr); t->so = mem(&p, sizeof(real) * nr); t->st = mem(&p, sizeof(real) * nr); t->sc = mem(&p, sizeof(real) * nr);
    t->seen = mem(&p, nr); t->todo = mem(&p, nr); t->flag = mem(&p, nr);
    t->order = mem(&p, 4 * nr); t->queue = mem(&p, 4 * nr); t->wait = mem(&p, 4 * nr); t->idx = mem(&p, 4 * mm); t->oth = mem(&p, 4 * mm); t->pq = mem(&p, 8 * t->Pq);
    double **v[] = {&t->Jbar, &t->G, &t->W, &t->m, &t->Nx, &t->NS, &t->g_, &t->A, &t->B}; for (int i = 0; i < 9; i++) *v[i] = mem(&p, 8 * size);
    t->H = mem(&p, 8 * hh); t->big = mem(&p, 8 * bigs); t->mat = mem(&p, 8 * mats); t->dinv = mem(&p, 8 * t->nb); t->Sig = mem(&p, 8 * ldw * ldw); t->tmpH = mem(&p, two || t->wide ? 0 : 8 * ldw * ldw);
    t->add = mem(&p, 8 * ldw); t->addf = mem(&p, 8 * ldw); t->dS = mem(&p, 8 * ldw); t->sq = mem(&p, 8 * ldw); t->count = mem(&p, 8 * ldw); t->rhs = mem(&p, 8 * rh); t->psum = mem(&p, 8 * K + 64); t->used = mem(&p, t->Pq);
    t->last = mem(&p, 80 * ldw); t->zero = mem(&p, 8 * ldw + 64); t->packB = mem(&p, 8 * GR * ldw); t->packW = mem(&p, 8 * GR * ldw); t->z = mem(&p, 64 * (Ke + 1)); t->e = mem(&p, 8 * (Ke + 1) * (mm + 8));
    if (t->wide) { double **c[] = {&t->x, &t->Mx, &t->Hx, &t->q, &t->u, &t->Mu, &t->Hu, &t->yy}; for (int i = 0; i < 8; i++) *c[i] = mem(&p, 8 * size); }
    if (t->o.column) { t->slot = mem(&p, 4 * nr); t->cr = mem(&p, 4 * nr); t->cdom = mem(&p, 4 * nr); t->cxd = mem(&p, sizeof(real) * nr); t->cxs = mem(&p, sizeof(real) * nr); t->cat = mem(&p, sizeof(real) * nr); t->Pl = mem(&p, sizeof(real) * ldw); t->Pc = mem(&p, 8 * ldw); t->Pb = mem(&p, 8 * ldw); }
    if (p > *arena + bytes) abort();
    t->safe = n - 1 - 8 / d; for (i64 i = t->safe < 0 ? 0 : t->safe; i < n; i++) memcpy(t->last + (i - t->safe) * ldw, t->X + i * d, 8 * d);
    for (i64 a = 0, q = 0; a < K; a++) for (i64 c = a + 1; c < K; c++, q++) { t->pq[2 * q] = a; t->pq[2 * q + 1] = c; }
    t->refresh = (i64)fmax(1, rint(n / (o->refresh * b))); t->check = (i64)fmax(1, rint(n / (o->check * b)));
    t->share = fmin(1, fmax(o->share, o->pay * D / n));
    lut(); t->limit = INFINITY; t->ratio = 1; t->pb1 = 1; t->first = 1; for (int i = 0; i < 1032; i++) t->ring[i] = 1e30;
    if (!t->g) { for (int i = 0; i < 16; i++) t->rng[i] = wy(); }
    /* second moment of the data, from a few rows (charged) */
    i64 s0 = (i64)rint(o->prior_rows * d); if (s0 < b) s0 = b; if (s0 > n) s0 = n;
    sample(t, t->order, n, s0);
    double *w = malloc(8 * s0); for (i64 i = 0; i < s0; i++) w[i] = 1.0 / s0;
    gram(t, t->Sig, ldw, s0, t->order, w); free(w);
    for (i64 i = 0; i < ldw; i++) for (i64 j = i + 1; j < ldw; j++) t->Sig[i * ldw + j] = t->Sig[j * ldw + i];
    for (i64 j = 0; j < d; j++) { t->dS[j] = t->Sig[j * (ldw + 1)]; t->sq[j] = s0 * t->dS[j]; t->mean2 += t->dS[j]; }
    t->sq_rows = s0; t->other = s0;
    if (t->g) for (i64 i = 0; i < n; i++) t->order[i] = i;
    permute(t, t->order, n); memset(t->todo, 1, n); t->left = n;
    data_moment(t);
    t->age = INFINITY; t->fresh_steps = -1; t->renew_at = d / (6.0 * (K + 1));
    return t;
}

static double bytes_of(const T *t) {                         /* memory of the run beyond the data: what is allocated */
    const double B = 8.0 * t->ldw * t->ldw, P = t->K == 2 ? 1 : t->Pq, E = (double)t->cap * t->Pp;
    return t->bytes + E * (2 * sizeof(real) + 48) + (t->Hs ? 0.5 * P * B : 0) + (t->invs ? 0.5 * t->Ke * B : 0) + (t->inv ? t->Ke * B : 0);
}
static void export(const T *t, double *o) {                  /* W, K x d */
    for (i64 a = 0; a < t->Ke; a++) for (i64 j = 0; j < t->d; j++) { const double w = t->W[a * t->ldw + j]; if (t->K == 2) { o[t->d + j] = w; o[j] = -w; } else o[a * t->d + j] = w; }
}
/* out: lines [rows read for a gradient, seconds, F, weights paid + rows of the first sample, updates]. Returns their number; the clock stops during the evaluations.
   status: 0 budget, 1 target reached, 2 not finite. cnt: rows, weights paid, other rows read, multiplications, then what report() of the numpy engine gives. */
i64 ct_run(const ct_args *A, double *out, i64 *status) {
    double t0 = now(), clock = 0, *We = NULL; const unsigned int csr = _mm_getcsr(); char *arena = NULL; i64 k = 0, npt = 0; int stop = 0;
    _mm_setcsr(csr | 0x8040);
    rs = seed_state(A->seed);
    T *t = make(A, &arena); args_t E = {0};
#ifdef PROFILE
    t->prof[S_SETUP] += now() - t0;
#endif
    E.n = A->n; E.d = A->d; E.K = A->K; E.lam = A->lam; E.y = A->y; *status = 0;
    while (!stop && t->grads + t->b <= A->limit) {
        gradient(t); second_moment(t); step(t);
        const int due = k < A->ngrid && t->grads >= A->grid[k], over = t->t >= A->maxupd || t->grads + t->b > A->limit;
        if (due || over) {
            clock += now() - t0; double F = NAN;
            if (A->eval) {
                if (!We) We = zeros(8 * t->size + 64);
                memcpy(We, t->W, 8 * t->size);
                F = objective(&E, A->X, A->d, We);
                if (!isfinite(F)) { *status = 2; stop = 1; } else if (F <= A->fstop) { *status = 1; stop = 1; }
            }
            double *o = out + 5 * npt++; o[0] = t->grads; o[1] = clock; o[2] = F; o[3] = t->paid + t->other; o[4] = t->t;
            while (k < A->ngrid && t->grads >= A->grid[k]) k++;
            if (A->look) { export(t, A->Wout); _mm_setcsr(csr); stop |= A->look(t->grads, t->paid + t->other, t->mul, t->t, bytes_of(t)); _mm_setcsr(csr | 0x8040); }
            if (over || clock > A->seconds) stop = 1;
            t0 = now();
        }
    }
    if (A->Wout) export(t, A->Wout);
    double *c = A->cnt; const double n = t->n;
    if (c) { double v[] = {t->grads, t->paid, t->other, t->mul, t->t, t->ratio, t->travel, t->short_, t->reread / n, t->apart / n, t->balanced, t->npay, t->nfac, t->ncheck, t->cg_steps, t->cg_solves, t->cg_worst, t->renewals, bytes_of(t)}; memcpy(c, v, sizeof v); }
    drop(t, arena); free(We);
    _mm_setcsr(csr);
    return npt;
}

/* the state of a run, update after update (test): rows read, W, weights paid */
i64 ct_trace(const ct_args *A, i64 most, double *info, i32 *read, double *Ws) {
    const unsigned int csr = _mm_getcsr(); char *arena = NULL; _mm_setcsr(csr | 0x8040); rs = seed_state(A->seed);
    T *t = make(A, &arena); i64 u = 0, at = 0;
    for (; u < most && t->grads + t->b <= A->limit; u++) {
        const i64 g0 = t->grads;
        gradient(t); const i64 m = t->grads - g0; memcpy(read + at, t->idx, 4 * m); at += m;
        second_moment(t); step(t);
        double *o = info + 6 * u; o[0] = m; o[1] = t->paid; o[2] = t->travel; o[3] = t->ratio; o[4] = t->reread; o[5] = t->cg_steps;
        for (i64 a = 0; a < t->Ke; a++) for (i64 j = 0; j < t->d; j++) Ws[u * t->Ke * t->d + a * t->d + j] = t->W[a * t->ldw + j];
    }
    drop(t, arena);
    _mm_setcsr(csr);
    return u;
}
