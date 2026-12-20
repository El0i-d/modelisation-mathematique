"""Nombres duaux a + b·ε avec ε² = 0 : la partie b transporte la dérivée.

Les parties `valeur` et `derivee` peuvent être des flottants ou des tableaux
numpy de même forme : un seul dual porte alors la dérivée de toute une colonne
d'échantillons, ce qui évite une boucle Python sur les 569 lignes.

Les fonctions `exp`, `log`, `sigmoid`, `softplus`, `moyenne` acceptent aussi
des flottants ou des tableaux ordinaires : une même fonction de perte s'évalue
ainsi sur des flottants ou se dérive sur des duaux sans être réécrite.
"""

import numpy as np


class Dual:
    """Nombre a + b·ε avec ε² = 0 ; `derivee` porte b, la dérivée de `valeur`."""

    # Empêche numpy de transformer `tableau * dual` en tableau d'objets :
    # numpy rend la main et Python appelle Dual.__rmul__.
    __array_ufunc__ = None

    def __init__(self, valeur, derivee=0.0):
        self.valeur = valeur
        self.derivee = derivee

    @staticmethod
    def _promouvoir(autre):
        """Un nombre ordinaire est un dual de dérivée nulle : une constante."""
        return autre if isinstance(autre, Dual) else Dual(autre)

    def __add__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur + autre.valeur, self.derivee + autre.derivee)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.valeur, -self.derivee)

    def __sub__(self, autre):
        return self + (-Dual._promouvoir(autre))

    def __rsub__(self, autre):
        return Dual._promouvoir(autre) - self

    def __mul__(self, autre):
        """(a + bε)(c + dε) = ac + (ad + bc)ε : la règle du produit."""
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur * autre.valeur,
                    self.derivee * autre.valeur + self.valeur * autre.derivee)

    __rmul__ = __mul__

    def __truediv__(self, autre):
        """(u/v)' = (u'v - uv') / v² : le signe moins est le piège classique."""
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur / autre.valeur,
                    (self.derivee * autre.valeur - self.valeur * autre.derivee)
                    / autre.valeur ** 2)

    def __rtruediv__(self, autre):
        return Dual._promouvoir(autre) / self

    def __pow__(self, n):
        """(uⁿ)' = n·uⁿ⁻¹·u' pour un exposant n constant."""
        return Dual(self.valeur ** n, n * self.valeur ** (n - 1) * self.derivee)

    def __repr__(self):
        return f"{self.valeur} + {self.derivee}·ε"


def _appliquer(u, f, f_prime):
    """Règle de la chaîne : f(u) a pour dérivée f'(u)·u'."""
    if isinstance(u, Dual):
        return Dual(f(u.valeur), f_prime(u.valeur) * u.derivee)
    return f(u)


def _sigmoid(z):
    """σ(z) = 1/(1+e^{-z}), écrite via tanh pour ne pas déborder si |z| est grand."""
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


def exp(u):
    return _appliquer(u, np.exp, np.exp)


def log(u):
    return _appliquer(u, np.log, lambda x: 1.0 / x)


def sin(u):
    return _appliquer(u, np.sin, np.cos)


def sigmoid(u):
    """σ' = σ(1 - σ), qui vaut au plus 1/4 (atteint en z = 0)."""
    return _appliquer(u, _sigmoid, lambda z: _sigmoid(z) * (1.0 - _sigmoid(z)))


def softplus(u):
    """log(1 + e^z), de dérivée σ(z) ; logaddexp évite le débordement de e^z."""
    return _appliquer(u, lambda z: np.logaddexp(0.0, z), _sigmoid)


def moyenne(u):
    """La moyenne est linéaire : on moyenne la valeur et la dérivée."""
    if isinstance(u, Dual):
        return Dual(np.mean(u.valeur), np.mean(u.derivee))
    return np.mean(u)


def gradient(fonction, point):
    """Gradient par duaux : on marque d'un ε une variable à la fois.

    Coûte autant d'évaluations de `fonction` que de variables (mode direct).
    """
    point = np.asarray(point, dtype=float)
    grad = np.zeros_like(point)
    for i in range(point.size):
        duaux = [Dual(valeur, 1.0 if j == i else 0.0)
                 for j, valeur in enumerate(point)]
        grad[i] = fonction(duaux).derivee
    return grad
