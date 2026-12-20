"""Descente de gradient à pas fixe w ← w - η∇f(w), et recherche du pas limite."""

import numpy as np


def descente(f, grad, w0, pas, iterations):
    """Renvoie (w final, historique des pertes f(w_0), ..., f(w_iterations))."""
    w = np.array(w0, dtype=float)
    pertes = [f(w)]
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(iterations):
            w = w - pas * grad(w)
            pertes.append(f(w))
            if not np.isfinite(pertes[-1]):
                break
    return w, np.array(pertes)


def a_converge(pertes, perte_optimale, tolerance=1e-6):
    """Vrai si la dernière perte est à moins de `tolerance` (relative) de l'optimum.

    Un simple « la perte a baissé » ne suffit pas : sur la perte logistique,
    dont le gradient est borné, un pas trop grand fait osciller la descente
    sans forcément exploser, et la perte peut rester finie et même inférieure
    à la perte de départ.
    """
    derniere = pertes[-1]
    return bool(np.isfinite(derniere)
                and derniere - perte_optimale <= tolerance * abs(perte_optimale))


def seuil_par_dichotomie(converge, pas_bas, pas_haut, precision=1e-3):
    """Encadre le pas limite : `converge(pas_bas)` vrai, `converge(pas_haut)` faux.

    Suppose la frontière unique entre les deux ; on resserre jusqu'à ce que
    (haut - bas) / bas < precision. Renvoie (bas, haut).

    Le seuil mesuré dépend du nombre d'itérations dans `converge` : juste sous
    le vrai seuil la convergence est lente (|1 - ηλ| proche de 1), ce qui tire
    la mesure vers le bas ; juste au-dessus l'instabilité part d'une composante
    minuscule et met du temps à se voir, ce qui la tire vers le haut.
    """
    if not converge(pas_bas) or converge(pas_haut):
        raise ValueError("l'intervalle de départ n'encadre pas le seuil")
    while (pas_haut - pas_bas) / pas_bas > precision:
        milieu = 0.5 * (pas_bas + pas_haut)
        if converge(milieu):
            pas_bas = milieu
        else:
            pas_haut = milieu
    return pas_bas, pas_haut
