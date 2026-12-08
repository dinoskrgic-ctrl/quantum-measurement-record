# G5 check: the Clifford reversal theta equals conjugation by an antiunitary Theta = W K that commutes with every Majorana
import os
# (the SYK "particle-hole" operator of Fidkowski-Kitaev / You-Ludwig-Xu / Sun-Ye), composed with Hermitian conjugation:
# theta(A) = Theta A^dagger Theta^{-1}. Then theta(H) = -H  <=>  Theta H Theta^{-1} = -H (q = 2 mod 4), and Theta B Theta^{-1} = -B.
import sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core')); from fastsyk import maj, pmul, dense, syk_ham, bdiag
for N in [8, 10, 12]:
    D = 2**(N//2); ch = [dense([(1, p)], D) for p in maj(N)]
    # W must satisfy W chi_k^* W^{-1} = chi_k. Try W = product of the odd (imaginary) or even (real) Majoranas.
    best = None
    for name, idx in [('odd', range(1, N, 2)), ('even', range(0, N, 2))]:
        W = np.eye(D, dtype=complex)
        for k in idx: W = W@ch[k]
        err = max(np.abs(W@c.conj()@np.linalg.inv(W) - c).max() for c in ch)
        errm = max(np.abs(W@c.conj()@np.linalg.inv(W) + c).max() for c in ch)
        print(f"N={N} W=prod {name}: max|W chi* W^-1 - chi| = {err:.1e}, (+chi) {errm:.1e}")
        if err < 1e-10: best = W
    if best is None: print('  no W found with + sign'); continue
    W = best; Wi = np.linalg.inv(W); conj = lambda A: W@A.conj()@Wi
    Gam = np.diag(np.prod(np.array(bdiag(N)), axis=0)).astype(complex)
    for q in [2, 4, 6]:
        H = syk_ham(N, q, 3); print(f"   q={q}: |Theta H Theta^-1 + H| = {np.abs(conj(H)+H).max():.1e}   |... - H| = {np.abs(conj(H)-H).max():.1e}")
    B = np.diag(bdiag(N)[0]).astype(complex)
    print(f"   Theta B Theta^-1 = -B: {np.abs(conj(B)+B).max():.1e};  Theta Gamma Theta^-1 = {'+' if np.abs(conj(Gam)-Gam).max()<1e-10 else '-'}Gamma (pred {'+' if (N*(N-1)//2)%2==0 else '-'})")
