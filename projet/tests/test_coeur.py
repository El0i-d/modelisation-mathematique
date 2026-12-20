"""Vérifications du cœur mathématique : duaux, gradient, spectre, descente."""

import math

import numpy as np
import pytest

import descente
import duaux
import logistique
import spectre


@pytest.fixture(scope="module")
def donnees():
    X, _, y, _ = logistique.charger_donnees(standardiser=True)
    return X, y


def test_derivee_duale_sin_x_sur_x_exacte_au_bit():
    # Valeurs attendues du TP3, exercice 2.2.
    x = duaux.Dual(2.0, 1.0)
    t = duaux.sin(x) / x
    analytique = math.cos(2.0) / 2.0 - math.sin(2.0) / 2.0 ** 2
    assert t.valeur == 0.45464871341284085
    assert t.derivee == -0.43539777497999166
    assert t.derivee == analytique


def test_operations_reflechies_et_negation():
    x = duaux.Dual(3.0, 1.0)
    u = 1 - 2 / x + (-x) ** 2  # u' = 2/x² + 2x
    assert u.derivee == pytest.approx(2 / 9 + 6, rel=1e-15)


def test_gradient_dual_egal_gradient_analytique(donnees):
    X, y = donnees
    w = np.random.default_rng(1).normal(scale=0.5, size=X.shape[1])
    g_dual = logistique.gradient_dual(w, X, y)
    g_main = logistique.gradient_analytique(w, X, y)
    assert np.max(np.abs(g_dual - g_main)) < 1e-12


def test_perte_identique_sur_flottants_et_duaux(donnees):
    X, y = donnees
    w = np.full(X.shape[1], 0.1)
    duaux_w = [duaux.Dual(v) for v in w]
    assert logistique.perte(duaux_w, X, y).valeur == logistique.perte(w, X, y)


def test_puissance_iteree_contre_svd(donnees):
    X, _ = donnees
    sigma, iterations, historique = spectre.puissance_iteree(X)
    reference = np.linalg.svd(X, compute_uv=False)[0]
    assert abs(sigma - reference) / reference < 1e-8
    assert len(historique) == iterations


def test_hessienne_majoree_par_L(donnees):
    X, _ = donnees
    w = np.random.default_rng(2).normal(size=X.shape[1])
    lam_max = spectre.valeurs_propres(spectre.hessienne(w, X))[-1]
    assert lam_max <= spectre.constante_lipschitz(X) * (1 + 1e-12)


def test_descente_pas_1_sur_L_fait_baisser_la_perte(donnees):
    X, y = donnees
    L = spectre.constante_lipschitz(X)
    _, pertes = descente.descente(lambda w: logistique.perte(w, X, y),
                                  lambda w: logistique.gradient_dual(w, X, y),
                                  np.zeros(X.shape[1]), 1 / L, 50)
    assert np.all(np.diff(pertes) < 0)


def test_dichotomie_retrouve_2_sur_L_sur_une_quadratique():
    # f(x, y) = (x² + 30y²)/2 : seuil exact 2/30 (TP3, étape 4).
    H = np.diag([1.0, 30.0])
    f = lambda v: 0.5 * v @ H @ v

    def converge(pas):
        _, pertes = descente.descente(f, lambda v: H @ v, [1.0, 1.0], pas, 2000)
        return pertes[-1] < 1e-12

    bas, haut = descente.seuil_par_dichotomie(converge, 0.01, 0.1, precision=1e-4)
    # Juste sous le seuil, |1 - ηλ| → 1 : 2000 itérations ne suffisent plus,
    # donc le seuil mesuré est un peu sous 2/30 (≈ 0,4 % ici), jamais au-dessus.
    assert haut <= 2 / 30 * (1 + 1e-4)
    assert bas >= 2 / 30 * 0.99
