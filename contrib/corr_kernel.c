/* corr_kernel.c: plain evolution under a list of two-qubit gates, with <Z_a> of every qubit at the end, and a
 * trajectory routine without cache blocking that also accepts a gate on the qubits (n-1, 0), which closes the
 * chain into a ring. Used by onestep.py. Reuses gate2(), weights() and project() of sv_kernel.c (which is included,
 * not modified). Conventions as in sv_kernel.c: qubit 0 is the most significant bit. Double precision only.
 */
#define REAL double
#define FNAME corr_kernel_unused_run_traj
#include "sv_kernel.c"

/* Gate on qubits (n-1, 0). The first qubit of the gate is qubit n-1 (least significant bit of the index), the second
 * is qubit 0 (most significant bit); the 4x4 matrix is in the basis |q_{n-1} q_0> = 00, 01, 10, 11. */
static void gate_wrap(double *restrict re, double *restrict im, size_t D, const double *restrict gr, const double *restrict gi)
{
    const size_t H = D/2;
    for (size_t k = 0; k < H; k += 2) {
        const size_t j[4] = {k, k + H, k + 1, k + H + 1};
        double a[4], b[4];
        for (int m = 0; m < 4; m++) { a[m] = re[j[m]]; b[m] = im[j[m]]; }
        for (int r = 0; r < 4; r++) {
            double x = 0, y = 0;
            for (int m = 0; m < 4; m++) { x += gr[4*r+m]*a[m] - gi[4*r+m]*b[m]; y += gr[4*r+m]*b[m] + gi[4*r+m]*a[m]; }
            re[j[r]] = x; im[j[r]] = y;
        }
    }
}

/* gq[g] >= 0: gate on qubits (gq[g], gq[g]+1); gq[g] < 0: gate on qubits (n-1, 0). */
static void apply_any(double *re, double *im, size_t D, int n, int q, const double *gr, const double *gi)
{
    if (q >= 0) gate2(re, im, D, (size_t)1 << (n - q - 2), gr, gi);
    else gate_wrap(re, im, D, gr, gi);
}

static int load(const double *psi, int n, const double *gates, int ng, double **re, double **im, double **gr, double **gi)
{
    const size_t D = (size_t)1 << n;
    *re = malloc(D*sizeof(double)); *im = malloc(D*sizeof(double));
    *gr = malloc((size_t)ng*16*sizeof(double)); *gi = malloc((size_t)ng*16*sizeof(double));
    if (!*re || !*im || !*gr || !*gi) { free(*re); free(*im); free(*gr); free(*gi); return 1; }
    for (size_t k = 0; k < D; k++) { (*re)[k] = psi[2*k]; (*im)[k] = psi[2*k+1]; }
    for (int g = 0; g < ng; g++)
        for (int k = 0; k < 16; k++) { (*gr)[16*g+k] = gates[32*g+2*k]; (*gi)[16*g+k] = gates[32*g+2*k+1]; }
    return 0;
}

/* psi   : 2*2^n doubles, interleaved (re, im); state on entry, evolved state on exit
 * gates : ng 4x4 complex matrices, row-major, interleaved; applied in the order given, the whole list L times
 * gq    : first qubit of each gate, or -1 for the gate on (n-1, 0)
 * z_out : if not NULL, n doubles: <Z_a> = (w0 - w1)/(w0 + w1) of the evolved state
 * returns 0, or 1 if memory could not be allocated. */
int evolve_z(double *psi, int n, const double *gates, const int *gq, int ng, int L, double *z_out)
{
    const size_t D = (size_t)1 << n;
    double *re, *im, *gr, *gi;
    if (load(psi, n, gates, ng, &re, &im, &gr, &gi)) return 1;
    for (int l = 0; l < L; l++)
        for (int g = 0; g < ng; g++) apply_any(re, im, D, n, gq[g], gr + 16*g, gi + 16*g);
    if (z_out)
        for (int a = 0; a < n; a++) {
            double w0, w1;
            weights(re, im, D, (size_t)1 << (n - a - 1), &w0, &w1);
            z_out[a] = (w0 - w1)/(w0 + w1);
        }
    for (size_t k = 0; k < D; k++) { psi[2*k] = re[k]; psi[2*k+1] = im[k]; }
    free(re); free(im); free(gr); free(gi);
    return 0;
}

/* One trajectory of the cyclic protocol (measure qubit t mod n after L periods), as run_traj of sv_kernel.c but
 * without cache blocking and with gates in any order, including the gate on (n-1, 0).
 * u : T uniform random numbers;  p_out : T probabilities of outcome +1. */
int run_traj_any(double *psi, int n, const double *gates, const int *gq, int ng, int L, int T, const double *u, double *p_out)
{
    const size_t D = (size_t)1 << n;
    double *re, *im, *gr, *gi;
    if (load(psi, n, gates, ng, &re, &im, &gr, &gi)) return 1;
    for (int t = 0; t < T; t++) {
        for (int l = 0; l < L; l++)
            for (int g = 0; g < ng; g++) apply_any(re, im, D, n, gq[g], gr + 16*g, gi + 16*g);
        const size_t R = (size_t)1 << (n - (t % n) - 1);
        double w0, w1;
        weights(re, im, D, R, &w0, &w1);
        const double p = w0/(w0 + w1);
        p_out[t] = p;
        double pc = p < 1e-13 ? 1e-13 : (p > 1 - 1e-13 ? 1 - 1e-13 : p);
        const int keep = !(u[t] < pc);
        project(re, im, D, R, keep, 1.0/sqrt(keep ? w1 : w0));
    }
    for (size_t k = 0; k < D; k++) { psi[2*k] = re[k]; psi[2*k+1] = im[k]; }
    free(re); free(im); free(gr); free(gi);
    return 0;
}
