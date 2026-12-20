"""H2 — Le pas sûr se lit sur σ_max(X) (puissance itérée vs SVD)."""

from _commun import *


def main():
    print("H2 — spectre et pas sûr")
    lignes, resultats = [], {}
    for nom, std in (("standardisées", True), ("brutes", False)):
        Xa, _, _, _ = donnees(std)
        n = Xa.shape[0]
        s = np.linalg.svd(Xa, compute_uv=False)
        sigma, it, _ = sp.puissance_iteree(Xa)
        # historique long (tol = 0) pour tracer la courbe d'erreur complète
        _, _, hist = sp.puissance_iteree(Xa, tol=0.0, iterations_max=80)
        L = sp.constante_lipschitz(Xa, sigma)
        ecart = abs(sigma - s[0]) / s[0]
        resultats[nom] = (s, hist, it)
        lignes.append([nom, f"{sigma:.10g}", f"{s[0]:.10g}", sci(ecart), it,
                       f"{s[1] / s[0]:.4f}", f"{L:.6g}", f"{2 / L:.5g}"])
        print(f"  {nom} : σ_max = {sigma:.10g} (SVD {s[0]:.10g}), écart {ecart:.1e}, "
              f"{it} itérations, σ2/σ1 = {s[1] / s[0]:.4f}, L = {L:.6g}, 2/L = {2 / L:.5g}")
    ecrire_tableau("h2_spectre",
                   ["données", "σ_max maison", "σ_max SVD", "écart relatif", "itérations (tol 1e-12)",
                    "σ2/σ1", "L", "2/L"], lignes)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, (nom, (s, hist, it)) in zip(axes, resultats.items()):
        err = np.abs(hist - s[0]) / s[0]
        k = np.arange(1, len(hist) + 1)
        ok = err > 5e-16  # sous le bruit d'arrondi la courbe n'a plus de sens
        r = s[1] / s[0]
        k0 = 1
        ax.semilogy(k[ok], err[ok], "o-", color=BLEU, ms=4, label="erreur relative sur σ_max")
        ax.semilogy(k, err[k0 - 1] * r ** (2 * (k - k0)), "--", color=ORANGE,
                    label=r"$(\sigma_2/\sigma_1)^{2k}$ (erreur sur $v$)")
        ax.semilogy(k, err[k0 - 1] * r ** (4 * (k - k0)), "--", color=VERT,
                    label=r"$(\sigma_2/\sigma_1)^{4k}$ (erreur sur $\sigma$)")
        ax.axvline(it, color=GRIS, ls=":", label=f"arrêt maison (tol 1e-12) : {it} it.")
        ax.axhline(EPS, color=ROUGE, ls=":", alpha=0.6, label="ε machine")
        ax.set_title(f"Données {nom} (σ2/σ1 = {r:.3f})")
        ax.set_xlabel("itération k")
        ax.set_ylim(1e-17, 3)
        # pente observée entre les itérations où l'erreur est entre 1e-3 et 1e-12
        m = (err > 1e-12) & (err < 1e-3)
        if m.sum() >= 3:
            pente = np.polyfit(k[m], np.log(err[m]), 1)[0]
            print(f"  {nom} : pente observée {np.exp(pente):.4f}/it. ; "
                  f"(σ2/σ1)^2 = {r ** 2:.4f}, (σ2/σ1)^4 = {r ** 4:.4f}")
            ax.text(0.97, 0.80, f"pente observée ≈ {np.exp(pente):.3f} par it.\n"
                    f"(σ2/σ1)² = {r ** 2:.3f}   (σ2/σ1)⁴ = {r ** 4:.3f}",
                    transform=ax.transAxes, ha="right", fontsize=9.5)
        ax.legend(loc="lower left")
    axes[0].set_ylabel("erreur relative |σ̂_k − σ_max| / σ_max")
    fig.suptitle("Convergence de la puissance itérée sur σ_max(X)")
    sauver(fig, "h2_puissance_iteree.png")


if __name__ == "__main__":
    main()
