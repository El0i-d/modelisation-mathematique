# Projet — Jusqu'où peut-on pousser le pas ?

Régression logistique entraînée par descente de gradient, gradient calculé par nombres duaux faits main ; question, hypothèses et premiers chiffres dans [PROTOCOLE.md](PROTOCOLE.md).

- `src/duaux.py` : classe `Dual` (a + bε, ε² = 0), fonctions `exp`, `log`, `sigmoid`, `softplus`, `moyenne`, et `gradient(f, w)` (une variable marquée à la fois).
- `src/logistique.py` : chargement de breast cancer (biais, découpage graine 0), perte régularisée, gradients analytique / dual / différences finies, prédiction.
- `src/spectre.py` : puissance itérée pour σ_max(X), constante L, hessienne, conditionnement.
- `src/descente.py` : descente à pas fixe, critère de convergence, dichotomie sur le pas limite.

Tests (depuis la racine du dépôt) : `.venv\Scripts\python.exe -m pytest projet/tests -q`

*À compléter : scripts d'expériences, figures et interprétation.*
