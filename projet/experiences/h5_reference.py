"""H5 — Référence scipy : L-BFGS-B avec le gradient dual contre la descente maison."""

import time

from scipy.optimize import minimize

from _commun import *
from descente import descente

LAM = REGULARISATION


def main():
    print("H5 — référence scipy")
    Xa, Xt, ya, yt = donnees()
    w_etoile, f_etoile = optimum(Xa, ya)
    L = sp.constante_lipschitz(Xa)
    comptes = {"f": 0, "g": 0}

    def f_compte(w):
        comptes["f"] += 1
        return lg.perte(w, Xa, ya)

    def g_dual(w):
        comptes["g"] += 1
        return lg.gradient_dual(w, Xa, ya)

    def g_ana(w):
        comptes["g"] += 1
        return lg.gradient_analytique(w, Xa, ya)

    lignes = []

    def ajouter(nom, w, it, nf, ng, t):
        lignes.append([nom, it, nf, ng, f"{lg.perte(w, Xa, ya):.10f}", sci(np.linalg.norm(w - w_etoile)),
                       f"{lg.exactitude(w, Xt, yt):.1%}", f"{t:.2f}"])
        print(f"  {nom} : it. {it}, éval. f {nf}, éval. ∇f {ng}, ‖w−w*‖ = {np.linalg.norm(w - w_etoile):.2e}, "
              f"test {lg.exactitude(w, Xt, yt):.1%}, {t:.2f} s")

    for nom, jac in (("L-BFGS-B, gradient dual", g_dual), ("L-BFGS-B, gradient analytique", g_ana)):
        comptes.update(f=0, g=0)
        t = time.perf_counter()
        res = minimize(f_compte, np.zeros(Xa.shape[1]), jac=jac, method="L-BFGS-B",
                       options=dict(ftol=1e-15, gtol=1e-10, maxiter=1000))
        ajouter(nom, res.x, res.nit, comptes["f"], comptes["g"], time.perf_counter() - t)

    # descente maison : η = 1/L, jusqu'à f − f* ≤ 1e-6 f* (nombre d'itérations connu par la version rapide)
    _, p = descente_rapide(Xa, ya, LAM, 1 / L, 100_000, f_etoile=f_etoile)
    k = len(p) - 1
    for nom, grad in (("descente η = 1/L, gradient dual", g_dual), ("descente η = 1/L, gradient analytique", g_ana)):
        comptes.update(f=0, g=0)
        t = time.perf_counter()
        w, pertes = descente(f_compte, grad, np.zeros(Xa.shape[1]), 1 / L, k)
        ajouter(nom, w, k, comptes["f"], comptes["g"], time.perf_counter() - t)
    # même descente, 20 000 itérations : pour comparer la distance à w*
    comptes.update(f=0, g=0)
    t = time.perf_counter()
    w, _ = descente(f_compte, g_ana, np.zeros(Xa.shape[1]), 1 / L, 20_000)
    ajouter("descente η = 1/L, 20 000 it., gradient analytique", w, 20_000, comptes["f"], comptes["g"],
            time.perf_counter() - t)

    ecrire_tableau("h5_reference",
                   ["méthode", "itérations", "éval. f", "éval. ∇f", "f finale", "‖w − w*‖", "exactitude test", "temps (s)"],
                   lignes, f"w* : Newton polis, f* = {f_etoile:.10f}. Descente arrêtée dès f − f* ≤ 10⁻⁶·f*. "
                   "La perte f est évaluée à chaque itération par la descente maison.")
    print(f"  accuracy test w* : {lg.exactitude(w_etoile, Xt, yt):.1%}")


if __name__ == "__main__":
    main()
