# Modélisation mathématique — rendu

Auteur : Éloi Dupasquier (projet solo), BUT Informatique, module de C. Guyeux.

Le dépôt contient deux parties séparées :

## `tp/` — solutions des TP

Chaque notebook s'exécute de haut en bas. Chaque exercice a son code et une interprétation chiffrée, et chaque notebook finit par des essais personnels.

- [`tp/tp1/tp1.ipynb`](tp/tp1/tp1.ipynb) : ce qu'une matrice sait faire (SVD, approximation de rang faible, rang effectif, puissance itérée). Essais personnels : images synthétiques (le rang faible mesure la séparabilité selon les axes, pas la simplicité) et vitesse de la puissance itérée en fonction de σ₂/σ₁.
- [`tp/tp2/tp2.ipynb`](tp/tp2/tp2.ipynb) : la marche aléatoire (matrice de transition, PageRank comparé à `networkx`, modèle de langue à un caractère, entropie). Essais personnels : vitesse de PageRank reliée à la deuxième valeur propre, et sur-apprentissage du modèle de langue quand on allonge le contexte.
- [`tp/tp3/tp3.ipynb`](tp/tp3/tp3.ipynb) : dériver, descendre, diverger (différences finies, nombres duaux, descente de gradient, conditionnement, bifurcations). Essais personnels : exposant de Lyapunov de la descente comparé à celui de la suite logistique, et effet du moment sur le conditionnement.

## `projet/` — projet personnel (noté)

**Jusqu'où peut-on pousser le pas ?** Une régression logistique est entraînée par des nombres duaux faits main. Le projet prédit à partir du spectre le pas au-delà duquel la descente cesse de converger, puis le mesure : la borne classique 2/L est 15 fois trop prudente, et la courbure à l'optimum donne le seuil à 0,02 % près. Il mesure aussi le prix du conditionnement.

Tout est dans [`projet/README.md`](projet/README.md) : la question, comment lancer, les résultats interprétés et les limites.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest projet/tests -q
python projet/experiences/run_all.py
```

## Usage de l'IA

J'ai utilisé Claude (Anthropic) pour écrire du code, lancer les expériences et rédiger les textes, aussi bien pour les TP que pour le projet. Le détail, avec ce que j'ai vérifié moi-même, est dans la section « Usage de l'IA » de [`projet/README.md`](projet/README.md).
