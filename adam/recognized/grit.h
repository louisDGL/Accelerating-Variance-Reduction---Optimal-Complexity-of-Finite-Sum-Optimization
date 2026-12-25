/* Arguments of the two dense codes of GRIT (grit2.c: two classes, gritk.c: more). Filled by grit.py, the only place where the constants have a value; the names of the rules are those of grit_rules.md. */
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
/* memory of a run: taken inside the clock and given back at its end, by the rule of the compiled Adam (cadam.c): huge pages from 2 MB on */
static inline void *memory(size_t b) { void *p; const size_t a = b >= 1 << 21 ? 1 << 21 : 64; b = (b + a - 1) / a * a; if (posix_memalign(&p, a, b)) abort(); if (a > 64) madvise(p, b, MADV_HUGEPAGE); return p; }
typedef void (*plan_t)(int64_t T, int64_t N, const int32_t *times, const double *v, const double *count, int32_t *order);      /* checks: order of pass T from the numbers of visits, v_i and u_i */
typedef int64_t (*tell_t)(int64_t visits, double seconds);                               /* called at a checkpoint, clock stopped, the point returned being in snap; not 0: stop */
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
