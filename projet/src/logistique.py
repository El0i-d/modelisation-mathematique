"""Régression logistique sur le jeu « breast cancer » de scikit-learn.

Modèle : p = σ(Xw), perte f(w) = moyenne de log(1 + e^z) - y·z + (λ/2)‖w‖²
avec z = Xw ; les deux premiers termes sont l'entropie croisée, écrite sous une
forme qui ne passe jamais par log(0).

Pourquoi λ > 0 : l'ensemble d'apprentissage standardisé est linéairement
séparable. Sans régularisation la perte tend vers 0 quand ‖w‖ → ∞, il n'y a
pas de minimum, et la hessienne « à l'optimum » tend vers 0. Avec λ, f est
λ-fortement convexe : minimum unique, conditionnement fini. Le biais est
régularisé comme les autres poids, pour que la hessienne soit exactement
XᵀDX/n + λI.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

import duaux

GRAINE = 0
REGULARISATION = 1e-2
PROPORTION_TEST = 0.2


def charger_donnees(standardiser=True):
    """Renvoie (X_app, X_test, y_app, y_test), colonne de biais en dernière position.

    La standardisation (moyenne 0, écart-type 1 par colonne) est apprise sur
    l'ensemble d'apprentissage seul, puis appliquée au test.
    """
    X, y = load_breast_cancer(return_X_y=True)
    X_app, X_test, y_app, y_test = train_test_split(
        X, y.astype(float), test_size=PROPORTION_TEST,
        random_state=GRAINE, stratify=y)
    if standardiser:
        moy, ecart = X_app.mean(axis=0), X_app.std(axis=0)
        X_app, X_test = (X_app - moy) / ecart, (X_test - moy) / ecart
    return ajouter_biais(X_app), ajouter_biais(X_test), y_app, y_test


def ajouter_biais(X):
    return np.hstack([X, np.ones((X.shape[0], 1))])


def perte(w, X, y, lam=REGULARISATION):
    """f(w) = moyenne(softplus(Xw) - y·Xw) + (λ/2)‖w‖².

    Écrite colonne par colonne pour accepter un vecteur de flottants comme une
    liste de duaux : c'est la même fonction qu'on évalue et qu'on dérive.
    """
    z = sum(X[:, j] * w[j] for j in range(X.shape[1]))
    penalite = sum(w[j] * w[j] for j in range(X.shape[1]))
    return duaux.moyenne(duaux.softplus(z) - y * z) + 0.5 * lam * penalite


def gradient_analytique(w, X, y, lam=REGULARISATION):
    """∇f(w) = Xᵀ(σ(Xw) - y) / n + λw, obtenu à la main."""
    return X.T @ (duaux.sigmoid(X @ w) - y) / X.shape[0] + lam * w


def gradient_dual(w, X, y, lam=REGULARISATION):
    """∇f(w) par nombres duaux, une variable marquée à la fois (d passes)."""
    return duaux.gradient(lambda v: perte(v, X, y, lam), w)


def gradient_differences_finies(w, X, y, h, lam=REGULARISATION):
    """Différence centrée composante par composante, de pas h (pour comparaison)."""
    grad = np.zeros_like(w, dtype=float)
    for i in range(w.size):
        e = np.zeros_like(grad)
        e[i] = h
        grad[i] = (perte(w + e, X, y, lam) - perte(w - e, X, y, lam)) / (2 * h)
    return grad


def predire(w, X):
    """Classe 1 si σ(Xw) ≥ 1/2, c'est-à-dire si Xw ≥ 0."""
    return (X @ w >= 0).astype(float)


def exactitude(w, X, y):
    return float(np.mean(predire(w, X) == y))
