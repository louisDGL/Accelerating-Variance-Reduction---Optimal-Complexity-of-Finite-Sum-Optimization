/* What the compiled codes of GRIT share. First part: arguments of the two dense codes of RampSAGA (grit2.c: two classes, gritk.c: more). Second part (SECOND_FORM defined): arguments, random numbers and
   checkpoints of RampNewton (gritq2.c) and of Laplace propagation (gritl.c). Filled by grit.py, the only place where the constants have a value; the names of the rules are those of grit_rules.md. */
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
/* memory of a run: taken inside the clock and given back at its end, by the rule of the compiled Adam (cadam.c): huge pages from 2 MB on */
static inline void *memory(size_t b) { void *p; const size_t a = b >= 1 << 21 ? 1 << 21 : 64; b = (b + a - 1) / a * a; if (posix_memalign(&p, a, b)) abort(); if (a > 64) madvise(p, b, MADV_HUGEPAGE); return p; }
typedef int64_t (*tell_t)(int64_t visits, double seconds);                               /* called at a checkpoint, clock stopped, the point returned being in snap; not 0: stop */
#ifndef SECOND_FORM
typedef void (*plan_t)(int64_t T, int64_t N, const int32_t *times, const double *v, const double *count, int32_t *order);      /* checks: order of pass T from the numbers of visits, v_i and u_i */
#define init step0
#define vfloor floor
#define beta0 beta
typedef struct {
    int64_t n, d, K, seed; const double *X; const int64_t *y;                            /* data: n x d doubles (C order), labels 0..K-1 */
    double lam, slope, step0, kappa, avg, floor, most, ridge, prior, lev, mem, fd1, acc, beta, w, cut;      /* the constants of the rules */
    double tol, tol1, numax, tmax;                                                       /* row equation: tolerance in the scores (tol1: first pass), coupling; limit of the clock in seconds (0: none) */
    int64_t ms, B, every, spread, mode, fit, mumode, conv, coh, plain, copy, maxit, jt, pf, sweeps, cols, opt[4];
    int64_t ngrid; const int64_t *grid;                                                  /* checkpoints: numbers of visits, increasing; the run does not depend on them */
    double *snap, *clock; int64_t *at; tell_t tell;                                        /* the point returned (ngrid x K x d, or one K x d with tell), seconds and visits at the checkpoints */
    const int64_t *first; const double *acc0; plan_t plan;                     /* checks: first order, start of the visit counters, later orders */
    double visits, evals, info[16]; int64_t done;
} args_t;
#else
#include <immintrin.h>
#include <time.h>
typedef struct {
    int64_t n, d, K; uint64_t seed; const double *X; const int64_t *y; double lam;        /* data: n x d doubles (C order), labels 0..K-1 */
    int64_t block, later, vectors; double grow, largest, pay, more, still, kept, near, chord, cut, cut_few, memory, errors;      /* the constants of the rules (cut_few: cut where the leverages are exact) */
    int64_t single, centre; double opt[16];                                              /* arithmetic: factor in single precision or not; rows centred: 0 when needed, 1 always, -1 never; opt: not used */
    int64_t ngrid; const int64_t *grid;                                                  /* checkpoints: numbers of visits, increasing; the run does not depend on them */
    double *snap, *clock; int64_t *at; tell_t tell; double tmax;                          /* the point returned (K x d), seconds and visits at the checkpoints; limit of the clock in seconds (0: none) */
    double mults, info[16]; int64_t done;
} args_t;
static inline double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
/* The checkpoints of a run. due: has one been passed after t visits? Then the clock stands still until told: in between the caller writes the point returned into o->snap (when it is given). */
typedef struct { int64_t k; double t0, hold, s; int stop; unsigned csr; } rec_t;
static inline int due(args_t *o, rec_t *r, int64_t t) {
    if (t < o->grid[r->k]) return 0;
    r->s = now() - r->t0 - r->hold; while (r->k < o->ngrid && t >= o->grid[r->k]) { o->at[r->k] = t; o->clock[r->k++] = r->s; } o->done = r->k; return 1;
}
static inline void told(args_t *o, rec_t *r, int64_t t, double mults) {
    o->mults = mults; if (o->tell) { const unsigned csr = _mm_getcsr(); _mm_setcsr(r->csr); if (o->tell(t, r->s)) r->stop = 1; _mm_setcsr(csr); }
    if (r->k >= o->ngrid || (o->tmax > 0 && r->s > o->tmax)) r->stop = 1;
    r->hold = now() - r->t0 - r->s;
}
/* Random numbers: a sequence per use, first state seed x 0x9E3779B97F4A7C15 + 1234567 (order of the rows) or + 7654321 (signs) */
static inline uint64_t wy(uint64_t *a) { *a += 0xa0761d6478bd642full; const __uint128_t p = (__uint128_t)*a * (*a ^ 0xe7037ed1a0b428dbull); return (uint64_t)(p >> 64) ^ (uint64_t)p; }
/* next rows of a uniform random permutation of 0 .. n-1 (Fisher-Yates, two rows for one number, only as far as they are needed) */
static __attribute__((noinline)) int64_t draw(uint64_t *rs, int32_t *idx, int64_t at, int64_t upto, int64_t n) {
    for (; at + 2 <= upto; at += 2) {
        const uint64_t r = wy(rs); int64_t j = at + (int64_t)(((r & 0xffffffffu) * (uint64_t)(n - at)) >> 32); int32_t q = idx[j]; idx[j] = idx[at]; idx[at] = q;
        j = at + 1 + (int64_t)(((r >> 32) * (uint64_t)(n - at - 1)) >> 32); q = idx[j]; idx[j] = idx[at + 1]; idx[at + 1] = q;
    }
    if (at < upto) { const int64_t j = at + (int64_t)(((wy(rs) >> 32) * (uint64_t)(n - at)) >> 32); const int32_t q = idx[j]; idx[j] = idx[at]; idx[at] = q; at++; }
    return at;
}
#endif
