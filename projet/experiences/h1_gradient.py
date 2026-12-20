"""H1 — Le gradient dual est exact, la différence finie ne l'est pas."""

from _commun import *


def difference_avant(w, X, y, h):
    g = np.zeros_like(w)
    f0 = lg.perte(w, X, y)
    for i in range(w.size):
        e = np.zeros_like(w)
        e[i] = h
        g[i] = (lg.perte(w + e, X, y) - f0) / h
    return g


def main():
    print("H1 — exactitude du gradient")
    Xa, _, ya, _ = donnees()
    w = 0.1 * np.random.default_rng(0).standard_normal(Xa.shape[1])
    ref = lg.gradient_analytique(w, Xa, ya)
    echelle = np.max(np.abs(ref))

    def ecart(g):
        return np.max(np.abs(g - ref)) / echelle

    err_dual = ecart(lg.gradient_dual(w, Xa, ya))
    hs = 10.0 ** np.arange(-1, -14.01, -0.25)
    err_avant = np.array([ecart(difference_avant(w, Xa, ya, h)) for h in hs])
    err_centree = np.array([ecart(lg.gradient_differences_finies(w, Xa, ya, h)) for h in hs])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(hs, err_avant, "o-", color=ORANGE, ms=3.5, label="différence avant (ordre 1)")
    ax.loglog(hs, err_centree, "s-", color=BLEU, ms=3.5, label="différence centrée (ordre 2)")
    ax.axhline(max(err_dual, 1e-18), color=VERT, lw=2,
               label=f"nombres duaux (écart {err_dual:.1e})")
    ax.axvline(np.sqrt(EPS), color=ORANGE, ls="--", alpha=0.8)
    ax.axvline(EPS ** (1 / 3), color=BLEU, ls="--", alpha=0.8)
    ax.text(np.sqrt(EPS) * 0.8, 3e-1, "√ε", color=ORANGE, ha="right", va="top")
    ax.text(EPS ** (1 / 3) * 1.25, 3e-1, "ε^(1/3)", color=BLEU, ha="left", va="top")
    ax.set_xlabel("pas h")
    ax.set_ylabel("erreur max relative sur le gradient")
    ax.set_title("Erreur du gradient vs pas h (écart au gradient analytique)")
    ax.set_ylim(1e-18, 1e1)
    ax.invert_xaxis()
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.17))
    sauver(fig, "h1_gradient.png")

    ia, ic = np.argmin(err_avant), np.argmin(err_centree)
    ecrire_tableau("h1_gradient", ["méthode", "erreur min", "h optimal", "h théorique"], [
        ["différence avant", sci(err_avant[ia]), sci(hs[ia]), f"√ε = {sci(np.sqrt(EPS))}"],
        ["différence centrée", sci(err_centree[ic]), sci(hs[ic]), f"ε^(1/3) = {sci(EPS ** (1 / 3))}"],
        ["nombres duaux", sci(err_dual), "—", "—"]],
        "Erreur max (relative à max|∇f|) au point w = 0,1·N(0,1), graine 0.")
    print(f"  écart dual = {err_dual:.2e}  |  avant : min {err_avant[ia]:.2e} en h={hs[ia]:.1e}"
          f"  |  centrée : min {err_centree[ic]:.2e} en h={hs[ic]:.1e}")


if __name__ == "__main__":
    main()
