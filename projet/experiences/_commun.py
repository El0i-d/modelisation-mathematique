"""Outils partagés par les scripts d'expériences : données, optimum, descente rapide, sorties."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

sys.stdout.reconfigure(encoding="utf-8")
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))

import duaux  # noqa: E402
import logistique as lg  # noqa: E402
import spectre as sp  # noqa: E402
from logistique import REGULARISATION  # noqa: E402

DOSSIER = RACINE / "resultats"
DOSSIER.mkdir(exist_ok=True)
EPS = np.finfo(float).eps

# Palette sobre, une couleur par rôle, identique dans toutes les figures.
BLEU, ORANGE, VERT, ROUGE, GRIS, VIOLET = (
    "#1f5fa8", "#e08a1e", "#2e8b57", "#c0392b", "#6b6b6b", "#7d4fa3")

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9.5,
})


def donnees(standardiser=True):
    return lg.charger_donnees(standardiser)


def perte_grad(w, X, y, lam=REGULARISATION):
    """f et ∇f en un seul passage (même formules que logistique.py, 5× plus vite)."""
    z = X @ w
    f = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * (w @ w)
    return f, X.T @ (duaux.sigmoid(z) - y) / X.shape[0] + lam * w


def optimum(X, y, lam=REGULARISATION):
    """(w*, f*) : L-BFGS-B serré, puis trois pas de Newton (hessienne de spectre.py)."""
    res = minimize(perte_grad, np.zeros(X.shape[1]), args=(X, y, lam), jac=True,
                   method="L-BFGS-B",
                   options=dict(maxiter=20000, maxfun=50000, ftol=1e-16, gtol=1e-12))
    w = res.x
    for _ in range(3):
        _, g = perte_grad(w, X, y, lam)
        w = w - np.linalg.solve(sp.hessienne(w, X, lam), g)
    return w, perte_grad(w, X, y, lam)[0]


def descente_rapide(X, y, lam, pas, iterations, w0=None, f_etoile=None, tol=1e-6):
    """Même descente que descente.descente (w ← w − η∇f), mais f et ∇f partagent Xw.

    Renvoie (w, pertes). Si f_etoile est donné, s'arrête dès que
    f − f* ≤ tol·|f*| (le tableau `pertes` est alors tronqué).
    """
    w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, dtype=float)
    pertes = np.empty(iterations + 1)
    n = X.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(iterations + 1):
            z = X @ w
            pertes[k] = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * (w @ w)
            if not np.isfinite(pertes[k]) or k == iterations:
                return w, pertes[:k + 1]
            if f_etoile is not None and pertes[k] - f_etoile <= tol * abs(f_etoile):
                return w, pertes[:k + 1]
            w = w - pas * (X.T @ (duaux.sigmoid(z) - y) / n + lam * w)
    return w, pertes


def verifier_coherence():
    """Garde-fou : la version rapide coïncide avec logistique.perte / gradient_analytique."""
    Xa, _, ya, _ = donnees()
    w = 0.1 * np.random.default_rng(1).standard_normal(Xa.shape[1])
    f, g = perte_grad(w, Xa, ya)
    assert abs(f - lg.perte(w, Xa, ya)) < 1e-13
    assert np.max(np.abs(g - lg.gradient_analytique(w, Xa, ya))) < 1e-13


def sauver(fig, nom):
    chemin = DOSSIER / nom
    fig.savefig(chemin)
    plt.close(fig)
    print(f"  figure : {chemin.name}")


def ecrire_tableau(nom, entetes, lignes, legende=""):
    """Écrit resultats/<nom>.csv et resultats/<nom>.md ; les cellules sont déjà du texte."""
    lignes = [[str(c) for c in ligne] for ligne in lignes]
    with open(DOSSIER / f"{nom}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(entetes)
        w.writerows(lignes)
    md = ["| " + " | ".join(entetes) + " |", "|" + "---|" * len(entetes)]
    md += ["| " + " | ".join(ligne) + " |" for ligne in lignes]
    texte = (f"{legende}\n\n" if legende else "") + "\n".join(md) + "\n"
    (DOSSIER / f"{nom}.md").write_text(texte, encoding="utf-8")
    print(f"  tableau : {nom}.md / .csv")


def sci(x, chiffres=3):
    return f"{x:.{chiffres - 1}e}"
