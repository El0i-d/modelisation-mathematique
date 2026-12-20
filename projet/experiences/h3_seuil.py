"""H3 — Le vrai seuil est bien plus grand que 2/L ; frontière, cycles, budgets, λ."""

import time

from _commun import *
from descente import a_converge, seuil_par_dichotomie

LAM = REGULARISATION
ITER_GRILLE = 10_000
DERNIERES = 50


def seuil(X, y, lam, f_etoile, pas_bas, pas_haut, iterations, precision=3e-4):
    """Seuil par dichotomie (descente.seuil_par_dichotomie) ; None si le départ n'encadre pas."""
    def converge(eta):
        _, p = descente_rapide(X, y, lam, eta, iterations)
        return a_converge(p, f_etoile)
    try:
        return seuil_par_dichotomie(converge, pas_bas, pas_haut, precision)
    except ValueError:
        return None


def main():
    print("H3 — seuil de convergence")
    t0 = time.time()
    Xa, _, ya, _ = donnees()
    n = Xa.shape[0]
    w_etoile, f_etoile = optimum(Xa, ya)
    L = sp.constante_lipschitz(Xa)
    lmax = sp.valeurs_propres(sp.hessienne(w_etoile, Xa))[-1]
    pred_locale = 2 / lmax
    print(f"  f* = {f_etoile:.10f}  L = {L:.5f}  2/L = {2 / L:.5f}  λmax(H*) = {lmax:.5f}  "
          f"2/λmax(H*) = {pred_locale:.4f}")

    # --- A. balayage fin : perte finale et 50 dernières pertes -----------------
    grille = np.unique(np.concatenate([
        np.geomspace(0.1 * 2 / L, 8.0, 36),
        np.arange(8.0, 1.5 * pred_locale + 1e-9, 0.05)]))
    finale = np.empty(grille.size)
    dernieres = []
    conv = np.empty(grille.size, dtype=bool)
    for i, eta in enumerate(grille):
        _, p = descente_rapide(Xa, ya, LAM, eta, ITER_GRILLE)
        finale[i] = p[-1] - f_etoile if np.isfinite(p[-1]) else np.inf
        dernieres.append(p[-DERNIERES:] - f_etoile)
        conv[i] = a_converge(p, f_etoile)
    seuil_des_pas = grille[conv].max()
    transitions = int(np.sum(conv[1:] != conv[:-1]))
    faux_sous = grille[(~conv) & (grille < pred_locale)]
    vrai_apres = grille[conv & (grille > pred_locale)]
    print(f"  balayage ({grille.size} pas, {ITER_GRILLE} it.) : plus grand pas convergent = "
          f"{seuil_des_pas:.3f} ; changements de statut convergé/non convergé : {transitions}")
    print(f"  pas non convergents sous 2/λmax(H*) : {len(faux_sous)} ; "
          f"pas convergents au-dessus : {len(vrai_apres)} ({', '.join(f'{v:.2f}' for v in vrai_apres[:8])})")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ok = np.isfinite(finale)
    ax.semilogy(grille[ok], np.maximum(finale[ok], 1e-17), "o-", color=BLEU, ms=3.2, lw=1,
                label=f"f − f* après {ITER_GRILLE:,} itérations".replace(",", " "))
    ax.axhline(1e-6 * f_etoile, color=GRIS, ls=":", label="critère : 10⁻⁶·f*")
    ax.axvline(2 / L, color=ROUGE, ls="--", label=f"2/L = {2 / L:.3f} (borne globale)")
    ax.axvline(pred_locale, color=VERT, ls="--", label=f"2/λmax(H*) = {pred_locale:.3f} (locale)")
    ax.set_xscale("log")
    ax.set_xlabel("pas η (échelle log)")
    ax.set_ylabel("perte finale moins optimum  f − f*")
    ax.set_title("Où la descente cesse-t-elle de converger ?")
    ax.text(0.02, 0.04, "plancher ≈ 10⁻¹⁷ : bruit d'arrondi", transform=ax.transAxes, color=GRIS, fontsize=9)
    ax.legend(loc="upper left")
    sauver(fig, "h3_perte_vs_pas.png")

    # --- B. zoom de type bifurcation, comme l'étape 5 du TP3 --------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
    for ax, (lo, hi) in zip(axes, ((pred_locale - 0.6, pred_locale + 0.9), (8.5, 1.5 * pred_locale))):
        for eta, d in zip(grille, dernieres):
            if lo <= eta <= hi:
                ax.plot(np.full(d.size, eta), np.maximum(d, 1e-17), ".", color=BLEU, ms=2.2)
        ax.set_yscale("log")
        ax.axvline(pred_locale, color=VERT, ls="--", label=f"2/λmax(H*) = {pred_locale:.3f}")
        ax.set_xlim(lo, hi)
        ax.set_xlabel("pas η")
        ax.legend(loc="upper left")
    axes[0].set_ylabel(f"{DERNIERES} dernières valeurs de f − f*")
    axes[0].set_title("Zoom autour du seuil prédit")
    axes[1].set_title("Au-delà du seuil : cycles et oscillations")
    fig.suptitle(f"Diagramme de bifurcation de la descente (après {ITER_GRILLE:,} itérations)".replace(",", " "))
    sauver(fig, "h3_bifurcation.png")

    # --- C. seuil mesuré selon le budget d'itérations ---------------------------
    budgets = [2_000, 5_000, 20_000, 50_000]
    mesures = []
    for b in budgets:
        r = seuil(Xa, ya, LAM, f_etoile, 0.93 * pred_locale, 1.06 * pred_locale, b)
        mesures.append(r)
        print(f"  budget {b:>6} it. : seuil dans {r if r is None else f'[{r[0]:.4f} ; {r[1]:.4f}]'}")
    lignes = [[f"{b:,}".replace(",", " "), "—" if r is None else f"[{r[0]:.4f} ; {r[1]:.4f}]",
               "—" if r is None else f"{(0.5 * sum(r)) / pred_locale - 1:+.2%}"]
              for b, r in zip(budgets, mesures)]
    ecrire_tableau("h3_seuil_budget", ["itérations", "seuil mesuré (bas ; haut)", "écart à 2/λmax(H*)"], lignes,
                   f"2/L = {2 / L:.4f}, 2/λmax(H*) = {pred_locale:.4f}, λ = {LAM}. "
                   "Dichotomie, précision relative 3·10⁻⁴, départ [−7 % ; +6 %] autour de la prédiction locale.")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bs = [b for b, r in zip(budgets, mesures) if r]
    ax.semilogx(bs, [0.5 * sum(r) for r in mesures if r], "o-", color=BLEU, label="seuil mesuré")
    ax.axhline(pred_locale, color=VERT, ls="--", label=f"2/λmax(H*) = {pred_locale:.3f}")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(bs)
    ax.set_xticklabels([f"{b:,}".replace(",", " ") for b in bs])
    ax.set_xlabel("budget d'itérations")
    ax.set_ylabel("seuil mesuré η")
    ax.set_title("Le seuil mesuré dépend du budget")
    ax.legend()
    sauver(fig, "h3_seuil_vs_budget.png")

    # --- D. dépendance en λ -----------------------------------------------------
    lignes, rapports = [], []
    lambdas = [1e-3, 1e-2, 1e-1, 1.0]
    for lam in lambdas:
        w_l, f_l = optimum(Xa, ya, lam)
        L_l = sp.constante_lipschitz(Xa, lam=lam)
        lm = sp.valeurs_propres(sp.hessienne(w_l, Xa, lam))[-1]
        pred = 2 / lm
        r = seuil(Xa, ya, lam, f_l, 0.9 * pred, 1.08 * pred, 20_000)
        mes = None if r is None else 0.5 * sum(r)
        rapports.append((lam, 2 / L_l, pred, mes))
        lignes.append([f"{lam:g}", f"{2 / L_l:.4f}", f"{pred:.4f}", "—" if mes is None else f"{mes:.4f}",
                       "—" if mes is None else f"{mes / (2 / L_l):.2f}", f"{pred / (2 / L_l):.2f}"])
        print(f"  λ = {lam:g} : 2/L = {2 / L_l:.4f}, 2/λmax(H*) = {pred:.4f}, mesuré = {mes}")
    ecrire_tableau("h3_seuil_lambda",
                   ["λ", "2/L", "2/λmax(H*)", "seuil mesuré (20 000 it.)", "mesuré / (2/L)", "prédit / (2/L)"],
                   lignes)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    lam_a = [r[0] for r in rapports]
    axes[0].loglog(lam_a, [r[1] for r in rapports], "s--", color=ROUGE, label="2/L")
    axes[0].loglog(lam_a, [r[2] for r in rapports], "^--", color=VERT, label="2/λmax(H*)")
    axes[0].loglog([r[0] for r in rapports if r[3]], [r[3] for r in rapports if r[3]], "o-",
                   color=BLEU, label="seuil mesuré")
    axes[0].set_xlabel("régularisation λ")
    axes[0].set_ylabel("pas η")
    axes[0].set_title("Seuils selon λ")
    axes[0].legend()
    axes[1].semilogx(lam_a, [r[3] / r[1] if r[3] else np.nan for r in rapports], "o-", color=BLEU,
                     label="mesuré / (2/L)")
    axes[1].semilogx(lam_a, [r[2] / r[1] for r in rapports], "^--", color=VERT, label="prédit / (2/L)")
    axes[1].axhline(1, color=ROUGE, ls="--", label="borne globale (= 1)")
    axes[1].set_xlabel("régularisation λ")
    axes[1].set_ylabel("rapport au pas sûr 2/L")
    axes[1].set_title("Combien la borne globale est-elle pessimiste ?")
    axes[1].legend()
    sauver(fig, "h3_seuil_vs_lambda.png")
    print(f"  durée h3 : {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
