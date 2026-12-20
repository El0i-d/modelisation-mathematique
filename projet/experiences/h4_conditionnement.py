"""H4 — Le conditionnement fixe la vitesse."""

import time

from _commun import *

LAM = REGULARISATION
TOL = 1e-6


def etat(X, y):
    """(w*, f*, L, κ(XᵀX), λmin(H*), λmax(H*)) pour des données X."""
    w, f = optimum(X, y)
    L = sp.constante_lipschitz(X)
    ev = sp.valeurs_propres(sp.hessienne(w, X))
    return w, f, L, sp.conditionnement(X.T @ X), ev[0], ev[-1]


def main():
    print("H4 — conditionnement")
    t0 = time.time()
    budget = 20_000
    lignes, courbes = [], {}
    for nom, std in (("standardisées", True), ("brutes", False)):
        Xa, _, ya, _ = donnees(std)
        w, f, L, kxx, mu, lmax = etat(Xa, ya)
        _, p = descente_rapide(Xa, ya, LAM, 1 / L, budget)
        ecart = p - f
        atteint = np.flatnonzero(ecart <= TOL * abs(f))
        k_cible = int(atteint[0]) if atteint.size else None
        courbes[nom] = (ecart, f, L, mu, lmax, k_cible)
        lignes.append([nom, sci(kxx), sci(lmax / mu), f"{L:.5g}", f"{1 / L:.3g}", f"{mu:.4g}", f"{lmax:.4g}",
                       k_cible if k_cible is not None else f"non atteint en {budget}"])
        print(f"  {nom} : κ(XᵀX) = {kxx:.2e}, κ(H*) = {lmax / mu:.2e}, L = {L:.5g}, "
              f"λmin(H*) = {mu:.4g}, λmax(H*) = {lmax:.4g}, itérations à η = 1/L : {k_cible}")
    ecrire_tableau("h4_conditionnement",
                   ["données", "κ(XᵀX)", "κ(H*)", "L", "η = 1/L", "λmin(H*)", "λmax(H*)", "itérations jusqu'à 10⁻⁶·f*"],
                   lignes, "Descente à η = 1/L depuis w = 0, λ = 10⁻².")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (nom, (ecart, f, L, mu, lmax, kc)) in zip(axes, courbes.items()):
        k = np.arange(ecart.size)
        e0 = ecart[0]
        ax.semilogy(k, np.maximum(ecart, 1e-17), color=BLEU, lw=2, label="mesuré  f − f*")
        ax.semilogy(k, e0 * (1 - LAM / L) ** k, "--", color=ROUGE,
                    label=r"$(1-1/\kappa_{borne})^k$,  $\kappa_{borne}=L/\lambda$ = " + f"{L / LAM:.3g}")
        ax.semilogy(k, e0 * (1 - mu / lmax) ** k, "--", color=ORANGE,
                    label=r"$(1-1/\kappa)^k$,  $\kappa=\kappa(H^*)$ = " + f"{lmax / mu:.3g}")
        ax.semilogy(k, e0 * (1 - mu / L) ** (2 * k), "--", color=VERT,
                    label=r"$(1-\mu/L)^{2k}$ (pas $1/L$, $\mu=\lambda_{min}(H^*)$)")
        ax.axhline(TOL * abs(f), color=GRIS, ls=":", label="cible 10⁻⁶·f*")
        ax.set_title(f"Données {nom}  (η = 1/L = {1 / L:.3g})")
        ax.set_xlabel("itération k")
        ax.set_ylim(1e-10, 3 * max(c[0][0] for c in courbes.values()))
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        if nom == "standardisées":
            ax.set_xlim(0, 6000)
        ax.legend(loc="upper right" if nom == "standardisées" else "lower left", fontsize=8.5)
    axes[0].set_ylabel("perte moins optimum  f − f*")
    fig.suptitle("Vitesse de la descente à η = 1/L : données standardisées vs brutes")
    sauver(fig, "h4_brut_vs_standardise.png")

    # --- famille à conditionnement contrôlé : une variable standardisée multipliée par s -------
    Xs, _, ys, _ = donnees(True)
    facteurs = [1, 2, 4, 8, 12, 16, 24]
    budget_f = 300_000
    res = []
    for s in facteurs:
        X = Xs.copy()
        X[:, 0] *= s
        w, f, L, kxx, mu, lmax = etat(X, ys)
        _, p = descente_rapide(X, ys, LAM, 1 / L, budget_f, f_etoile=f)
        ok = p[-1] - f <= TOL * abs(f)
        res.append((s, lmax / mu, L, mu, lmax, len(p) - 1 if ok else None, p[0] - f, f))
        print(f"  échelle ×{s:g} : κ(H*) = {lmax / mu:.1f}, L = {L:.4g}, λmin = {mu:.4g}, "
              f"itérations = {len(p) - 1 if ok else 'non atteint'}")
    lignes = [[f"{s:g}", f"{kap:.1f}", f"{L:.4g}", f"{mu:.4g}", it if it is not None else f"> {budget_f}",
               f"{np.log(TOL * abs(fs) / e0) / np.log(1 - 1 / kap):.0f}",
               f"{np.log(TOL * abs(fs) / e0) / (2 * np.log(1 - mu / L)):.0f}"]
              for s, kap, L, mu, lmax, it, e0, fs in res]
    ecrire_tableau("h4_famille",
                   ["facteur d'échelle", "κ(H*)", "L", "λmin(H*)", "itérations mesurées",
                    "loi (1−1/κ)^k", "loi (1−μ/L)^2k"], lignes,
                   "Première variable standardisée multipliée par le facteur ; η = 1/L, cible f − f* ≤ 10⁻⁶·f*. "
                   "Lois : k = ln(cible/(f(0)−f*)) / ln(1−1/κ) et / (2 ln(1−μ/L)) (cible 10⁻⁶·f*).")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, indice, etiquette in ((axes[0], 1, "κ(H*) = λmax(H*)/λmin(H*)"), (axes[1], None, "L / λmin(H*)  (rapport pas 1/L ↔ courbure minimale)")):
        x = np.array([r[1] if indice else r[2] / r[3] for r in res])
        mesures = np.array([r[5] if r[5] else np.nan for r in res])
        ax.loglog(x, mesures, "o-" if indice is None else "o", color=BLEU, label="itérations mesurées")
        k_prot = [np.log(TOL * abs(r[7]) / r[6]) / np.log(1 - 1 / r[1]) for r in res]
        k_loc = [np.log(TOL * abs(r[7]) / r[6]) / (2 * np.log(1 - r[3] / r[2])) for r in res]
        ax.loglog(x, k_prot, "s--", color=ORANGE, label=r"loi du protocole $(1-1/\kappa(H^*))^k$")
        ax.loglog(x, k_loc, "^--", color=VERT, label=r"loi $(1-\mu/L)^{2k}$, $\mu=\lambda_{min}(H^*)$")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(etiquette)
        ax.legend()
    axes[0].set_ylabel("itérations pour f − f* ≤ 10⁻⁶·f*  (η = 1/L)")
    fig.suptitle("Coût d'un mauvais conditionnement : une variable standardisée multipliée par s (1 à 24)")
    sauver(fig, "h4_iterations_vs_kappa.png")
    print(f"  durée h4 : {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
