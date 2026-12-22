# Jusqu'où peut-on pousser le pas ?

*Régression logistique entraînée par des nombres duaux faits main : prédire depuis le spectre le pas au-delà duquel la descente de gradient cesse de converger, et mesurer ce que coûte le conditionnement.*

Éloi Dupasquier — projet solo, module de modélisation mathématique (C. Guyeux), BUT Informatique.

## La question

Quand on écrit une descente de gradient, on choisit un pas η « usuel » (0,01, 0,001) et on espère. Le TP3 a montré que ce réflexe fait diverger Rosenbrock et que, sur une quadratique, la frontière est exacte : η < 2/L. Ce projet pose la même question sur un vrai problème d'apprentissage, une régression logistique sur 455 tumeurs du jeu *breast cancer*. **La théorie dit-elle où se trouve le pas limite, et à quel point se trompe-t-elle ?**

La réponse courte : la borne classique 2/L, qu'on lit sur la plus grande valeur singulière des données, est **15 fois trop prudente**. La vraie frontière est donnée à 0,02 % près par la courbure *à l'arrivée*, 2/λmax(H*). Au-delà, la descente n'explose pas : elle se met à osciller en cycle d'ordre 2, puis de façon désordonnée, comme la suite logistique du TP3.

## Notions du module mobilisées

| Notion | Où | Rôle dans le projet |
|---|---|---|
| Dérivation automatique (nombres duaux) | `src/duaux.py`, `src/logistique.py` | Le gradient de la perte est calculé par des duaux, jamais par différence finie |
| Différences finies, epsilon machine | `experiences/h1_gradient.py` | Montrer que les duaux sont exacts et pas la différence finie |
| SVD, méthode de la puissance itérée | `src/spectre.py`, `experiences/h2_spectre.py` | σmax(X), d'où la constante L et le pas « sûr » 2/L |
| Descente de gradient, seuil η < 2/λ | `src/descente.py`, `experiences/h3_seuil.py` | Le pas limite, mesuré par dichotomie |
| Bifurcations et cycles (TP3, étape 5) | `experiences/h3_cycles.py` | Ce qui se passe au-delà du seuil |
| Conditionnement κ | `experiences/h4_conditionnement.py` | Le prix de données mal mises à l'échelle |
| Comparaison à la bibliothèque | `experiences/h5_reference.py` | scipy (L-BFGS-B), nourri par le gradient dual |

Chaque brique faite main est confrontée à sa référence : duaux contre gradient analytique, puissance itérée contre `np.linalg.svd`, descente contre `scipy.optimize.minimize`.

## Lancer

Depuis la racine du dépôt, venv activé (`pip install -r requirements.txt`) :

```powershell
python -m pytest projet/tests -q
python projet/experiences/run_all.py
```

`run_all.py` lance les six scripts en parallèle (≈ 3 min). Les figures (`.png`) et les tableaux (`.md` et `.csv`) arrivent dans `projet/resultats/` ; les chiffres bruts sont rassemblés dans [resultats/RESULTATS.md](resultats/RESULTATS.md). Le protocole écrit avant les expériences est dans [PROTOCOLE.md](PROTOCOLE.md).

## Cadre

- Données : `load_breast_cancer` (569 tumeurs, 30 mesures), variables standardisées, colonne de biais ajoutée (d = 31), 80 % pour l'apprentissage (n = 455), graine 0.
- Perte : f(w) = moyenne(log(1 + e^{Xw}) − y·Xw) + (λ/2)‖w‖², avec λ = 10⁻².
- « Converger » : atteindre f − f* ≤ 10⁻⁶·f* dans le budget d'itérations, f* étant obtenu par L-BFGS-B suivi de trois pas de Newton.

**Pourquoi λ > 0.** Je ne l'avais pas prévu. Sans régularisation, les 455 tumeurs standardisées sont linéairement séparables : la perte tend vers 0 (8,6·10⁻¹³) pendant que ‖w‖ part vers 2·10⁴. Il n'y a alors pas de minimum, et la courbure « à l'optimum » vaut 10⁻¹¹ : la question du seuil n'a plus de sens. Avec λ, la perte est fortement convexe et w* existe.

## Résultats

### H1 — Le gradient dual est exact, la différence finie ne l'est jamais

![Erreur du gradient selon le pas h](resultats/h1_gradient.png)

| méthode | meilleure erreur relative | h optimal mesuré | h théorique |
|---|---|---|---|
| nombres duaux | 6,1·10⁻¹⁶ | aucun réglage | — |
| différence avant | 1,0·10⁻⁸ | 3,2·10⁻⁸ | √ε = 1,5·10⁻⁸ |
| différence centrée | 3,3·10⁻¹¹ | 1,0·10⁻⁵ | ε^(1/3) = 6,1·10⁻⁶ |

Les deux différences finies tracent le V attendu : à gauche, l'arrondi domine (erreur en ε/h) ; à droite, la troncature (en h ou h²). Leur minimum tombe au bon ordre de grandeur, mais aucun pas ne descend sous 10⁻¹¹. Le dual n'est pas à 0, mais à 6·10⁻¹⁶, soit quelques ulps. Ce n'est pas un défaut : il effectue les opérations dans un autre ordre que la formule analytique Xᵀ(σ(Xw) − y)/n + λw, et l'arrondi diffère. C'est la seule erreur qui reste, et elle ne dépend d'aucun réglage.

### H2 — Le pas « sûr » se lit sur σmax(X)

Comme σ'(z) ≤ 1/4, la hessienne vérifie ∇²f ≼ XᵀX/(4n) + λI. D'où L = σmax(X)²/(4n) + λ, et η < 2/L garantit la convergence depuis n'importe quel point de départ.

![Convergence de la puissance itérée](resultats/h2_puissance_iteree.png)

| données | σmax maison | écart à la SVD | itérations | σ₂/σ₁ | L | 2/L |
|---|---|---|---|---|---|---|
| standardisées | 77,72692306 | 1,1·10⁻¹³ | 18 | 0,658 | 3,3295 | 0,6007 |
| brutes | 27 818,47 | 1,3·10⁻¹⁶ | 4 | 0,081 | 4,25·10⁵ | 4,70·10⁻⁶ |

**Écart avec mon protocole.** J'avais prévu une erreur qui décroît en (σ₂/σ₁)² par itération. La mesure donne 0,187 par itération, soit (σ₂/σ₁)⁴ = 0,187 et non (σ₂/σ₁)² = 0,432. L'explication : la puissance itérée travaille sur XᵀX, dont les valeurs propres sont σ². Le *vecteur* converge donc en (σ₂/σ₁)² par itération, mais la *valeur* calculée à partir de ce vecteur (un quotient de Rayleigh) a une erreur du second ordre en l'erreur sur le vecteur. Les exposants s'additionnent : 2 + 2 = 4. Elle converge donc deux fois plus vite, en échelle logarithmique.

### H3 — Le vrai seuil est 15 fois plus loin que la borne

![Perte finale selon le pas](resultats/h3_perte_vs_pas.png)

Sur 150 pas entre 0,06 et 13,75 (10 000 itérations chacun), tous les pas jusqu'à 9,15 convergent et aucun pas à partir de 9,20 ne converge. Il n'y a qu'**une seule frontière**, ce qui justifie après coup la dichotomie.

| grandeur | valeur |
|---|---|
| borne globale 2/L | 0,6007 |
| prédiction locale 2/λmax(H*) | 9,1643 |
| seuil mesuré (dichotomie, 20 000 itérations) | [9,1650 ; 9,1674] |
| rapport seuil / (2/L) | 15,3 |

**Pourquoi la borne est si prudente.** L suppose que chaque tumeur contribue à la courbure avec le poids maximal σ'(z) = 1/4, ce qui n'arrive qu'en z = 0, c'est-à-dire pour un point exactement sur la frontière de décision. À l'optimum, la plupart des tumeurs sont classées avec assurance (|z| grand), leur σ'(z) est presque nul et elles ne courbent presque plus la perte. Il ne reste que les cas litigieux. La courbure réelle λmax(H*) = 0,218 est 15 fois plus faible que L = 3,33.

**Le départ est pourtant instable, et cela ne gêne pas.** En w = 0, tous les z valent 0, donc σ'(z) = 1/4 partout et λmax(H(0)) = L exactement. Un pas de 9 est alors 15 fois au-dessus du seuil *local*. J'ai suivi la courbure le long de la trajectoire ([resultats/h3_premiers_pas.md](resultats/h3_premiers_pas.md)) :

| itération k | f − f* | λmax(H(w_k)) | 2/λmax(H(w_k)) |
|---|---|---|---|
| 0 | 0,596 | 3,329 | 0,60 |
| 1 | 1,31 | 0,061 | 33,0 |
| 10 | 0,088 | 0,107 | 18,8 |
| 25 | 6,0·10⁻⁵ | 0,218 | 9,19 |

Le premier pas fait *monter* la perte (de 0,60 à 1,31). Il projette w dans une région où les sigmoïdes saturent et où la courbure s'effondre à 0,061. La descente redescend ensuite, et la courbure remonte vers sa valeur finale 0,218. Le seuil est donc fixé par la courbure **à l'arrivée**, pas au départ. C'est pour cela que 2/L, qui ne connaît que le pire cas, se trompe autant ici.

**Le seuil dépend du budget d'itérations.**

![Seuil mesuré selon le budget](resultats/h3_seuil_vs_budget.png)

| itérations | seuil mesuré | écart à 2/λmax(H*) |
|---|---|---|
| 2 000 | [9,1837 ; 9,1860] | +0,22 % |
| 5 000 | [9,1720 ; 9,1743] | +0,10 % |
| 20 000 | [9,1650 ; 9,1674] | +0,02 % |
| 50 000 | [9,1650 ; 9,1674] | +0,02 % |

Juste au-dessus du seuil, la composante de w − w* le long du vecteur propre dominant est multipliée à chaque pas par |1 − η·λmax(H*)|, qui dépasse à peine 1. À η = 9,185, ce facteur vaut 1,0045. Partie d'un résidu d'arrondi, cette composante met des milliers d'itérations à devenir visible. Avec un budget court, un pas légèrement trop grand passe donc pour convergent. Le seuil mesuré s'approche de la prédiction par au-dessus et se stabilise dès 20 000 itérations.

**Le rapport dépend de la régularisation.**

![Seuil selon λ](resultats/h3_seuil_vs_lambda.png)

| λ | 2/L | 2/λmax(H*) | mesuré | mesuré / (2/L) |
|---|---|---|---|---|
| 10⁻³ | 0,6023 | 14,853 | 14,860 | 24,7 |
| 10⁻² | 0,6007 | 9,164 | 9,167 | 15,3 |
| 10⁻¹ | 0,5849 | 3,308 | 3,308 | 5,7 |
| 1 | 0,4630 | 0,8604 | 0,8603 | 1,86 |

Plus λ est grand, plus w* est petit, plus les z restent proches de 0, et plus σ'(z) reste proche de 1/4 : l'optimum ressemble au point de départ, et la borne pessimiste devient presque juste (facteur 1,86 à λ = 1). À l'inverse, un modèle peu régularisé classe avec assurance, et la borne s'éloigne (facteur 25 à λ = 10⁻³). Dans les quatre cas, la prédiction locale et la mesure coïncident à mieux que 0,05 %.

### Au-delà du seuil : cycle d'ordre 2, puis désordre

![Diagramme de bifurcation](resultats/h3_bifurcation.png)

Le diagramme montre une seule valeur de perte juste au-dessus du seuil, puis une dispersion à partir de η ≈ 9,7. Une seule valeur de perte ne prouve pas qu'on est sur un point fixe. J'ai donc cherché la période des itérés eux-mêmes ([resultats/h3_cycles.md](resultats/h3_cycles.md)) :

| η | η / seuil | régime | part de w − w* portée par v₁ | changement de signe sur v₁ |
|---|---|---|---|---|
| 9,0 | 0,98 | converge | — | — |
| 9,2 | 1,004 | cycle de période 2 | 0,98 | à chaque pas |
| 9,6 | 1,048 | cycle de période 2 | 0,83 | à chaque pas |
| 9,8 | 1,069 | aucune période ≤ 128 | 0,76 | à chaque pas |
| 11,0 | 1,20 | aucune période ≤ 128 | 0,46 | 86 % des pas |
| 13,0 | 1,42 | aucune période ≤ 128 | 0,38 | 76 % des pas |

Juste au-dessus du seuil, l'itéré saute d'un côté à l'autre de w*, le long du vecteur propre dominant v₁ (98 % de l'écart). C'est la direction où 1 − η·λmax passe sous −1. Les deux points du cycle sont presque symétriques autour de w*, mais pas tout à fait : à η = 9,3, la perte alterne entre f − f* = 9,6·10⁻⁴ et 1,06·10⁻³. En échelle logarithmique, ces deux valeurs se confondent, d'où la valeur apparemment unique sur le diagramme. L'asymétrie vient des termes d'ordre 3 de la perte, que l'analyse linéaire autour de w* ignore. Le cycle ne grandit pas sans fin, parce que la sigmoïde sature et que la courbure baisse quand on s'éloigne de w*. C'est exactement le mécanisme du TP3 (f(x) = x²/2 − x³/3) : le point fixe perd sa stabilité, et un cycle d'ordre 2 naît à sa place. En montant η, d'autres directions s'en mêlent (la part de v₁ tombe à 38 %), et on ne trouve plus de période jusqu'à 128. La perte reste toujours finie : le gradient de la logistique est borné, rien ne part à l'infini.

### H4 — Le prix du conditionnement

![Données brutes contre standardisées](resultats/h4_brut_vs_standardise.png)

| données | κ(XᵀX) | κ(H*) | L | itérations à η = 1/L |
|---|---|---|---|---|
| standardisées | 1,05·10⁵ | 21,8 | 3,33 | 1 234 |
| brutes | 3,77·10¹² | 3,93·10⁶ | 4,25·10⁵ | non atteint en 20 000 (f − f* ≈ 0,08) |

Les données brutes mélangent des aires de l'ordre de 1 000 et des lissés de l'ordre de 0,1. Le pas sûr est dicté par la variable la plus grande, et la variable la plus petite n'avance presque pas. Même standardisées, κ(XᵀX) reste à 10⁵ : rayon, périmètre et aire sont presque proportionnels, donc XᵀX est presque singulière. Pour ramener κ(H*) à 21,8, il faut les deux : la standardisation seule laisserait environ 10⁵ (en retirant λ de la hessienne à w*), et la régularisation seule laisse 3,93·10⁶ sur les données brutes.

![Itérations selon le conditionnement](resultats/h4_iterations_vs_kappa.png)

**Écart avec mon protocole.** J'avais prévu des itérations en κ(H*). Pour le tester, j'ai multiplié une variable par s = 1 à 24 :

| s | κ(H*) | L/λmin(H*) | itérations | loi en κ(H*) | loi (1 − λmin/L)^{2k} |
|---|---|---|---|---|---|
| 1 | 21,8 | 333 | 1 234 | 333 | 2 597 |
| 4 | 21,5 | 658 | 2 454 | 329 | 5 153 |
| 24 | 359,8 | 14 640 | 54 657 | 5 644 | 114 923 |

Entre s = 1 et s = 4, κ(H*) ne bouge pas, mais les itérations doublent. Elles suivent L/λmin(H*) : le rapport entre s = 24 et s = 1 vaut 44,3 en mesure, contre 44,0 pour L/λmin. La raison : le pas 1/L est fixé par la constante *globale* L, pas par la courbure locale λmax(H*). La direction la plus lente est donc contractée de (1 − λmin/L) par pas, et c'est elle qui fixe la durée. κ(H*) ne serait le bon indicateur qu'avec un pas réglé sur λmax(H*). La loi (1 − λmin/L)^{2k} surestime d'un facteur 2,1 constant : la direction lente ne porte qu'une partie de l'écart initial.

### H5 — Face à scipy

| méthode | évaluations de ∇f | ‖w − w*‖ | exactitude test | temps (indicatif) |
|---|---|---|---|---|
| L-BFGS-B, gradient dual | 33 | 1,3·10⁻⁷ | 98,2 % | 0,42 s |
| L-BFGS-B, gradient analytique | 33 | 1,3·10⁻⁷ | 98,2 % | 0,01 s |
| descente η = 1/L, gradient dual | 1 234 | 4,1·10⁻³ | 98,2 % | 15,2 s |
| descente η = 1/L, gradient analytique | 1 234 | 4,1·10⁻³ | 98,2 % | 0,19 s |

L-BFGS-B, nourri par mon gradient dual, retrouve la même solution avec 37 fois moins de gradients. Il estime la courbure au fil des pas, donc il fait ce que ma descente à pas fixe ne fait pas. L'exactitude sur les tumeurs mises de côté est la même partout (98,2 %) : bien optimiser au-delà d'un certain point ne change pas les prédictions.

Le gradient dual coûte environ 80 fois le gradient analytique. Ce n'est pas un accident : en mode direct, chaque dérivée partielle demande un passage complet, avec une seule variable marquée d'un ε. Ici, il faut 31 passages pour 31 paramètres, plus le coût des objets Python. C'est la raison d'être du mode inverse (la rétropropagation des réseaux de neurones), qui donne tout le gradient pour le prix d'environ un passage.

## Ce que le protocole n'avait pas prévu

1. Les données standardisées sont séparables : sans régularisation, il n'y a pas de minimum (voir Cadre).
2. L'erreur sur σmax converge en (σ₂/σ₁)⁴, pas en (σ₂/σ₁)² (H2).
3. La borne 2/L est valide, mais 15 fois trop prudente. Le premier pas fait d'ailleurs monter la perte avant de converger (H3).
4. Le seuil mesuré dépend du nombre d'itérations (H3).
5. Le nombre d'itérations suit L/λmin(H*), pas κ(H*) (H4).

## Limites

- **Un seul jeu de données, un seul modèle.** Le facteur 15 est propre à *breast cancer* avec λ = 10⁻². Le mécanisme (σ' faible à l'optimum) est général, mais l'ampleur ne l'est pas.
- **λ n'est pas optimisé.** 10⁻² a été choisi pour rendre le problème bien posé, pas par validation croisée. Le tableau en λ montre que la conclusion en dépend fortement.
- **La prédiction locale est circulaire.** Calculer 2/λmax(H*) demande w*, c'est-à-dire d'avoir déjà résolu le problème. Elle explique le seuil, mais elle ne permet pas de choisir le pas à l'avance. En pratique, seule la borne 2/L est utilisable a priori.
- **La frontière unique n'est vérifiée que sur une grille** de 150 pas et un départ w = 0. Un autre point de départ pourrait, en principe, converger ou non différemment près du seuil.
- **Le régime au-delà du seuil n'est que décrit.** Je montre le cycle d'ordre 2 et l'absence de période ≤ 128 ensuite, mais je n'ai pas localisé de cascade de doublements (périodes 4, 8…) ni calculé d'exposant de Lyapunov. Le mot « chaos » n'est donc pas démontré ici.
- **H2 sur données brutes** ne repose que sur 4 itérations : la pente n'y est pas mesurable.
- **Le gradient dual n'est pas fait pour cette taille de problème** (80 fois plus lent). Il sert de référence exacte, pas d'outil de production.

## Pistes

- Choisir le pas en cours de route : estimer λmax(H(w_k)) par une puissance itérée sur la hessienne, en utilisant des produits hessienne-vecteur calculés par des duaux de duaux. Le tableau des premiers pas montre que le pas pourrait passer de 0,6 à plus de 9 dès les premières itérations.
- Ajouter un moment (heavy ball), qui fait passer la dépendance de L/λmin à sa racine carrée. Je l'ai mesuré sur une quadratique dans les essais personnels du TP3.
- Écrire un mode inverse minimal pour comparer son coût à celui des duaux.

## Usage de l'IA

J'ai travaillé avec Claude (Anthropic) comme assistant, à toutes les étapes. Il a :
- découpé le projet en étapes et rédigé le protocole à partir de mes choix ;
- écrit la majeure partie du code de `src/` et `experiences/`, ainsi que les tests ;
- lancé les expériences et rédigé une première version de ce README.

Les écarts au protocole (séparabilité, exposant 4, loi en L/λmin) sont apparus aux mesures. Ils n'ont pas été supposés d'avance.

**Ma part.** J'ai choisi le sujet parmi plusieurs pistes proposées, et fixé le cadre (travail solo, périmètre adapté à l'échéance). Le code et la première rédaction ont été produits avec l'assistant. Mon travail a ensuite été de vérifier ce qu'il avait calculé, de comprendre chaque résultat et de corriger ce qui n'allait pas. Voici ce que j'ai vérifié moi-même :

- J'ai relancé les tests (8 réussis) et toutes les expériences (`run_all.py`, environ 3 min), puis regardé chaque figure.
- J'ai recalculé  L = σmax²/(4n) + λ = 3,3295 et 2/L = 0,6007, à partir de σmax = 77,727 et n = 455, en retrouvant d'où vient le facteur 1/4 (σ' = σ(1 − σ) ≤ 1/4).
- J'ai vérifié la règle du produit des nombres duaux (ε² = 0) et la dérivée σ' = σ(1 − σ), puis je les ai retrouvées dans `duaux.py`.
- J'ai testé les duaux sur t(x) = sin(x)/x en x = 2 : la dérivée obtenue, −0,43539777…, est égale à cos(2)/2 − sin(2)/4 calculé à part.
- J'ai observé moi-même le seuil : à η = 9,0 la descente converge ; à η = 9,3 la perte alterne entre 9,6·10⁻⁴ et 1,06·10⁻³, c'est le cycle d'ordre 2.
- J'ai changé λ (0,1 au lieu de 0,01) : η = 3,2 converge, η = 3,4 non, ce qui encadre bien le seuil prédit de 3,308.
- J'ai vérifié qu'en w = 0 la plus grande valeur propre de la hessienne vaut exactement L (3,3295), parce que σ'(0) = 1/4 pour toutes les tumeurs.
- J'ai constaté que sans régularisation les données d'apprentissage sont séparables (perte ≈ 10⁻¹⁴, ‖w‖ ≈ 24 000, aucune erreur), ce qui justifie λ = 0,01.
- J'ai relu tout ce README en confrontant chaque interprétation à sa figure.
- Pour les TP : j'ai relancé les trois notebooks sans erreur, refait le calcul de stockage du TP1 (la compression ne gagne plus rien dès k = 277), vérifié les valeurs de PageRank du TP2 (`tp` 0,3167, `accueil` 0,2152), et refait le calcul du seuil de Rosenbrock du TP3 (2/1 506 ≈ 0,0013, donc 0,01 est 7,5 fois trop grand).

**Ce que je n'ai pas vérifié en détail** : le code des scripts d'expériences H4 et H5 ligne par ligne, et la recherche de période des cycles (`h3_cycles.py`), dont je n'ai contrôlé que le résultat à η = 9,3.