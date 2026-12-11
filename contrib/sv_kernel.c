/* sv_kernel.c: state-vector kernel for one trajectory of a fixed brickwork circuit with mid-circuit Z measurements.
 *
 * Conventions (identical to code/prxq/g1_circuits.py and v6/code/e1_floquet.py):
 *   - qubit 0 is the most significant bit of the basis index, so a gate on qubits (i, i+1) is
 *     kron(eye(2**i), G, eye(2**(n-i-2)));
 *   - measuring qubit a gives outcome +1 (bit 0) with probability p = sum of |psi_k|^2 over indices with bit a = 0;
 *   - the outcome is +1 if u < p, the state is projected and renormalised.
 *
 * One call evolves ONE trajectory through T measurements. Nothing is allocated per gate: the state is held as two
 * real arrays (re, im), every two-qubit gate is one in-place sweep, and no 2^n x 2^n matrix is ever built.
 *
 * Compile with -DREAL=double (default) or -DREAL=float for the working precision of the state. Probabilities are
 * always accumulated in double.
 */
#include <stddef.h>
#include <stdlib.h>
#include <math.h>

#ifndef REAL
#define REAL double
#endif
#ifndef FNAME
#define FNAME run_traj_f64
#endif

/* Two-qubit gate on a (sub)vector of `len` amplitudes. R = number of amplitudes below the second qubit of the gate
 * (R = 2^(n-i-2) for a gate on qubits i, i+1); len must be a multiple of 4R. gr, gi: real and imaginary parts of
 * the 4x4 matrix, row-major. */
static void gate2(REAL *restrict re, REAL *restrict im, size_t len, size_t R, const REAL *restrict gr, const REAL *restrict gi)
{
#define ROW(k) \
    const REAL x##k = gr[4*k]*a0 - gi[4*k]*b0 + gr[4*k+1]*a1 - gi[4*k+1]*b1 + gr[4*k+2]*a2 - gi[4*k+2]*b2 + gr[4*k+3]*a3 - gi[4*k+3]*b3; \
    const REAL y##k = gr[4*k]*b0 + gi[4*k]*a0 + gr[4*k+1]*b1 + gi[4*k+1]*a1 + gr[4*k+2]*b2 + gi[4*k+2]*a2 + gr[4*k+3]*b3 + gi[4*k+3]*a3;
    if (R >= 4) {
        for (size_t b = 0; b < len; b += 4*R) {
            REAL *restrict r0 = re + b, *restrict r1 = r0 + R, *restrict r2 = r1 + R, *restrict r3 = r2 + R;
            REAL *restrict i0 = im + b, *restrict i1 = i0 + R, *restrict i2 = i1 + R, *restrict i3 = i2 + R;
            for (size_t r = 0; r < R; r++) {
                const REAL a0 = r0[r], a1 = r1[r], a2 = r2[r], a3 = r3[r];
                const REAL b0 = i0[r], b1 = i1[r], b2 = i2[r], b3 = i3[r];
                ROW(0) ROW(1) ROW(2) ROW(3)
                r0[r] = x0; r1[r] = x1; r2[r] = x2; r3[r] = x3;
                i0[r] = y0; i1[r] = y1; i2[r] = y2; i3[r] = y3;
            }
        }
    } else {
        /* R = 1 or 2: the four amplitudes of a group are close together; loop over groups with constant strides
         * so that the compiler can vectorise across groups. */
        const size_t G = len/(4*R);
        for (size_t s = 0; s < R; s++) {
            REAL *restrict pr = re + s, *restrict pi = im + s;
            const size_t st = 4*R;
            for (size_t h = 0; h < G; h++) {
                const REAL a0 = pr[st*h], a1 = pr[st*h + R], a2 = pr[st*h + 2*R], a3 = pr[st*h + 3*R];
                const REAL b0 = pi[st*h], b1 = pi[st*h + R], b2 = pi[st*h + 2*R], b3 = pi[st*h + 3*R];
                ROW(0) ROW(1) ROW(2) ROW(3)
                pr[st*h] = x0; pr[st*h + R] = x1; pr[st*h + 2*R] = x2; pr[st*h + 3*R] = x3;
                pi[st*h] = y0; pi[st*h + R] = y1; pi[st*h + 2*R] = y2; pi[st*h + 3*R] = y3;
            }
        }
    }
#undef ROW
}

static double sumsq(const REAL *restrict x, size_t m)
{
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    size_t k = 0;
    for (; k + 8 <= m; k += 8) {
        s0 += (double)x[k]*(double)x[k];     s1 += (double)x[k+1]*(double)x[k+1];
        s2 += (double)x[k+2]*(double)x[k+2]; s3 += (double)x[k+3]*(double)x[k+3];
        s4 += (double)x[k+4]*(double)x[k+4]; s5 += (double)x[k+5]*(double)x[k+5];
        s6 += (double)x[k+6]*(double)x[k+6]; s7 += (double)x[k+7]*(double)x[k+7];
    }
    for (; k < m; k++) s0 += (double)x[k]*(double)x[k];
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

/* Weights of the two outcomes of a Z measurement on the qubit with R = 2^(n-a-1) amplitudes below it. */
static void weights(const REAL *re, const REAL *im, size_t D, size_t R, double *w0, double *w1)
{
    double s0 = 0, s1 = 0;
    for (size_t b = 0; b < D; b += 2*R) {
        s0 += sumsq(re + b, R) + sumsq(im + b, R);
        s1 += sumsq(re + b + R, R) + sumsq(im + b + R, R);
    }
    *w0 = s0; *w1 = s1;
}

static void project(REAL *re, REAL *im, size_t D, size_t R, int keep, REAL scale)
{
    for (size_t b = 0; b < D; b += 2*R) {
        REAL *kr = re + b + (keep ? R : 0), *ki = im + b + (keep ? R : 0);
        REAL *zr = re + b + (keep ? 0 : R), *zi = im + b + (keep ? 0 : R);
        for (size_t r = 0; r < R; r++) { kr[r] *= scale; ki[r] *= scale; zr[r] = 0; zi[r] = 0; }
    }
}

/* psi     : 2*2^n doubles, interleaved (re, im); initial state on entry, final state on exit
 * gates   : ng*32 doubles, each a 4x4 complex matrix, row-major, interleaved (re, im)
 * gq      : first qubit of each gate
 * n1      : the first n1 gates form the first layer of the period, the remaining ng-n1 the second layer;
 *           gates within a layer must act on disjoint qubits (checked by the Python caller)
 * L       : periods between measurements;  T : measurements;  t0 : index of the first measurement (site = t mod n)
 * site    : < 0 for the cyclic protocol (measure qubit t mod n), otherwise always measure this qubit
 * u       : T uniform random numbers;  p_out : T probabilities of outcome +1 (before clipping)
 * kb      : cache blocking. Gates on qubits >= kb are applied block by block (blocks of 2^(n-kb) amplitudes), the
 *           second layer of one period together with the first layer of the next. kb = 0 means one block.
 * returns 0, or 1 if memory could not be allocated. */
int FNAME(double *psi, int n, const double *gates, const int *gq, int ng, int n1, int L, int T, int t0, int site,
          const double *u, double *p_out, int kb)
{
    const size_t D = (size_t)1 << n;
    if (kb < 0) kb = 0;
    if (kb > n - 2) kb = n - 2;
    const size_t B = (size_t)1 << (n - kb);
    REAL *re = malloc(D*sizeof(REAL)), *im = malloc(D*sizeof(REAL));
    REAL *gr = malloc((size_t)ng*16*sizeof(REAL)), *gi = malloc((size_t)ng*16*sizeof(REAL));
    if (!re || !im || !gr || !gi) { free(re); free(im); free(gr); free(gi); return 1; }
    for (size_t k = 0; k < D; k++) { re[k] = (REAL)psi[2*k]; im[k] = (REAL)psi[2*k+1]; }
    for (int g = 0; g < ng; g++)
        for (int k = 0; k < 16; k++) { gr[16*g+k] = (REAL)gates[32*g+2*k]; gi[16*g+k] = (REAL)gates[32*g+2*k+1]; }
#define RLOW(g) ((size_t)1 << (n - gq[g] - 2))
    for (int t = 0; t < T; t++) {
        /* first layer of the first period, low gates, block by block */
        for (size_t b = 0; b < D; b += B)
            for (int g = 0; g < n1; g++) if (gq[g] >= kb) gate2(re + b, im + b, B, RLOW(g), gr + 16*g, gi + 16*g);
        for (int l = 0; l < L; l++) {
            /* high gates of both layers: full sweeps, in circuit order */
            for (int g = 0; g < ng; g++) if (gq[g] < kb) gate2(re, im, D, RLOW(g), gr + 16*g, gi + 16*g);
            /* low gates: second layer of this period, then first layer of the next one */
            for (size_t b = 0; b < D; b += B) {
                for (int g = n1; g < ng; g++) if (gq[g] >= kb) gate2(re + b, im + b, B, RLOW(g), gr + 16*g, gi + 16*g);
                if (l < L - 1)
                    for (int g = 0; g < n1; g++) if (gq[g] >= kb) gate2(re + b, im + b, B, RLOW(g), gr + 16*g, gi + 16*g);
            }
        }
        const int a = site < 0 ? (t0 + t) % n : site;
        const size_t R = (size_t)1 << (n - a - 1);
        double w0, w1;
        weights(re, im, D, R, &w0, &w1);
        const double p = w0/(w0 + w1);
        p_out[t] = p;
        double pc = p < 1e-13 ? 1e-13 : (p > 1 - 1e-13 ? 1 - 1e-13 : p);
        const int keep = !(u[t] < pc);            /* outcome +1 (bit 0) if u < p */
        project(re, im, D, R, keep, (REAL)(1.0/sqrt(keep ? w1 : w0)));
    }
#undef RLOW
    for (size_t k = 0; k < D; k++) { psi[2*k] = (double)re[k]; psi[2*k+1] = (double)im[k]; }
    free(re); free(im); free(gr); free(gi);
    return 0;
}
