"""Spectre utile au choix du pas : σ_max(X), hessienne de la perte, conditionnement."""

import numpy as np

import duaux
from logistique import REGULARISATION


def puissance_iteree(X, tol=1e-12, iterations_max=10_000, graine=0):
    """σ_max(X) par puissance itérée sur XᵀX : v ← XᵀXv / ‖XᵀXv‖.

    L'erreur sur la direction décroît comme (σ₂/σ₁)² par itération.
    Renvoie (σ_max, nombre d'itérations, historique des estimations).
    On s'arrête quand l'estimation varie de moins de `tol` en relatif.
    """
    v = np.random.default_rng(graine).standard_normal(X.shape[1])
    v /= np.linalg.norm(v)
    historique = []
    sigma = 0.0
    for k in range(1, iterations_max + 1):
        u = X.T @ (X @ v)
        nouveau = np.sqrt(np.linalg.norm(u))  # ‖XᵀXv‖ → σ₁² quand v → v₁
        v = u / np.linalg.norm(u)
        historique.append(nouveau)
        if abs(nouveau - sigma) <= tol * nouveau:
            return nouveau, k, np.array(historique)
        sigma = nouveau
    return sigma, iterations_max, np.array(historique)


def constante_lipschitz(X, sigma_max=None, lam=REGULARISATION):
    """L = σ_max(X)² / (4n) + λ : majore la hessienne car σ'(z) ≤ 1/4."""
    if sigma_max is None:
        sigma_max = puissance_iteree(X)[0]
    return sigma_max ** 2 / (4 * X.shape[0]) + lam


def hessienne(w, X, lam=REGULARISATION):
    """∇²f(w) = Xᵀ diag(σ(z)(1-σ(z))) X / n + λI avec z = Xw."""
    p = duaux.sigmoid(X @ w)
    return (X.T * (p * (1 - p))) @ X / X.shape[0] + lam * np.eye(X.shape[1])


def valeurs_propres(M):
    """Valeurs propres d'une matrice symétrique, par ordre croissant."""
    return np.linalg.eigvalsh(M)


def conditionnement(M):
    """κ = λ_max / λ_min d'une matrice symétrique positive."""
    lam = valeurs_propres(M)
    return lam[-1] / lam[0]
