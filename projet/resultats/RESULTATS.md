# Résultats bruts des expériences

Généré par `.venv\Scripts\python.exe projet/experiences/run_all.py` (≈ 3 min, scripts lancés en parallèle, graine 0).
Données : breast cancer, d = 31, n = 455, λ = 10⁻² sauf mention. f* = 0,0974736471 (L-BFGS-B + 3 pas de Newton, ‖∇f(w*)‖ ≈ 10⁻¹⁷).
Convergence = f − f* ≤ 10⁻⁶·f*. Constat-clé de lecture : les tableaux `.md`/`.csv` portent les mêmes chiffres que ci-dessous.

## H1 — gradient dual vs différences finies
Figure : `h1_gradient.png` — tableau : `h1_gradient.md`
| méthode | erreur max relative | h optimal | h théorique |
|---|---|---|---|
| nombres duaux | 6,1·10⁻¹⁶ | — | — |
| différence avant | 1,0·10⁻⁸ | 3,2·10⁻⁸ | √ε = 1,5·10⁻⁸ |
| différence centrée | 3,3·10⁻¹¹ | 1,0·10⁻⁵ | ε^(1/3) = 6,1·10⁻⁶ |

Observé : le dual est exact à quelques ulps (pas 0), sans réglage ; les deux différences finies tracent un V dont le minimum tombe au bon ordre de grandeur de √ε et ε^(1/3), mais n'atteignent que 10⁻⁸ et 10⁻¹¹.

## H2 — spectre, puissance itérée, L
Figure : `h2_puissance_iteree.png` — tableau : `h2_spectre.md`
| données | σ_max maison | écart à la SVD | itérations | σ₂/σ₁ | L | 2/L |
|---|---|---|---|---|---|---|
| standardisées | 77,72692306 | 1,1·10⁻¹³ | 18 | 0,658 | 3,3295 | 0,6007 |
| brutes | 27818,47001 | 1,3·10⁻¹⁶ | 4 | 0,081 | 4,25·10⁵ | 4,70·10⁻⁶ |

Observé : l'erreur relative **sur σ_max** décroît de 0,187 par itération = (σ₂/σ₁)⁴ (pente ajustée 0,1869 contre (σ₂/σ₁)⁴ = 0,1870), et non (σ₂/σ₁)² = 0,432 comme dans le protocole : (σ₂/σ₁)² est le taux de l'erreur sur le vecteur, l'erreur sur la norme est d'ordre deux. Sur les données brutes la convergence est plus rapide que (σ₂/σ₁)⁴ (3 points seulement).

## H3 — seuil de convergence
Figures : `h3_perte_vs_pas.png`, `h3_bifurcation.png`, `h3_seuil_vs_budget.png`, `h3_seuil_vs_lambda.png` — tableaux : `h3_seuil_budget.md`, `h3_seuil_lambda.md`

Grandeurs : 2/L = 0,6007 ; λ_max(H*) = 0,21824 ; prédiction locale 2/λ_max(H*) = 9,1643.

Balayage de 150 pas de η = 0,06 à 13,75 (10 000 itérations par pas, 36 pas log de 0,06 à 8 puis pas de 0,05) :
- tous les pas de 0,06 à 9,15 convergent (même 0,10×(2/L) : f − f* ≈ 10⁻¹⁰, plancher d'arrondi ≈ 10⁻¹⁷ dès η ≳ 0,14) ; **aucun** pas ≥ 9,20 ne converge → frontière **unique** sur la grille (1 seul changement de statut) ;
- au-delà du seuil la perte finale n'est pas monotone en η : f − f* vaut 10⁻⁴ à 10⁻³ juste au-dessus du seuil (une seule valeur de perte sur les 50 dernières itérations jusqu'à η ≈ 9,65), puis se disperse (cycles longs ou chaos) entre 10⁻⁵ et ≈ 1 pour η ≳ 9,7. La perte reste finie (gradient borné) : pas de divergence à l'infini.

Seuil mesuré (dichotomie, précision relative 3·10⁻⁴, départ [0,93 ; 1,06]×prédiction) selon le budget :
| itérations | seuil mesuré | écart à 2/λ_max(H*) |
|---|---|---|
| 2 000 | [9,1837 ; 9,1860] | +0,22 % |
| 5 000 | [9,1720 ; 9,1743] | +0,10 % |
| 20 000 | [9,1650 ; 9,1674] | +0,02 % |
| 50 000 | [9,1650 ; 9,1674] | +0,02 % |

Dépendance en λ (20 000 itérations) :
| λ | 2/L | 2/λ_max(H*) | mesuré | mesuré/(2/L) |
|---|---|---|---|---|
| 10⁻³ | 0,6023 | 14,853 | 14,860 | 24,7 |
| 10⁻² | 0,6007 | 9,164 | 9,167 | 15,3 |
| 10⁻¹ | 0,5849 | 3,308 | 3,308 | 5,7 |
| 1 | 0,4630 | 0,8604 | 0,8603 | 1,86 |

Observé : le seuil mesuré approche 2/λ_max(H*) par au-dessus et se stabilise à +0,02 % entre 20 000 et 50 000 itérations ; la borne globale 2/L est pessimiste d'un facteur 15 à λ = 10⁻², de 1,9 à 25 selon λ. À λ = 10⁻¹ le mesuré (3,3080) est même 0,007 % *sous* la prédiction (dans la précision de la dichotomie, 3·10⁻⁴).

## H3 bis — régime au-delà du seuil et premiers pas
Script : `h3_cycles.py` — tableaux : `h3_cycles.md`, `h3_premiers_pas.md`

- η = 9,2 à 9,6 : cycle de période 2 exacte (tolérance 10⁻⁹·‖w*‖), l'écart w − w* est porté à 98 % (η = 9,2) puis 83 % (η = 9,6) par le vecteur propre dominant v₁ de H*, avec changement de signe à chaque pas. η ≥ 9,8 : aucune période ≤ 128 ; la part de v₁ tombe à 38 % à η = 13.
- Depuis w = 0 à η = 9 : λmax(H(0)) = 3,329 = L (σ' = 1/4 partout) ; le premier pas fait monter f − f* de 0,596 à 1,31 et fait tomber λmax(H) à 0,061 ; la courbure remonte ensuite vers 0,218 (atteinte vers k = 25).

## H4 — conditionnement
Figures : `h4_brut_vs_standardise.png`, `h4_iterations_vs_kappa.png` — tableaux : `h4_conditionnement.md`, `h4_famille.md`

| données | κ(XᵀX) | κ(H*) | L | itérations à η = 1/L |
|---|---|---|---|---|
| standardisées | 1,05·10⁵ | 21,8 | 3,33 | 1 234 |
| brutes | 3,77·10¹² | 3,93·10⁶ | 4,25·10⁵ | non atteint en 20 000 (f − f* ≈ 0,08 au bout) |

Famille à conditionnement contrôlé (variable 0 standardisée × s, η = 1/L ; λ_min(H*) = λ = 0,01 partout) :
| s | κ(H*) | L | L/λ_min | itérations mesurées | loi (1−1/κ(H*))^k | loi (1−μ/L)^2k |
|---|---|---|---|---|---|---|
| 1 | 21,8 | 3,33 | 333 | 1 234 | 333 | 2 597 |
| 2 | 20,7 | 3,88 | 388 | 1 442 | 317 | 3 028 |
| 4 | 21,5 | 6,58 | 658 | 2 454 | 329 | 5 153 |
| 8 | 47,3 | 18,4 | 1 842 | 6 879 | 734 | 14 456 |
| 12 | 95,8 | 38,4 | 3 839 | 14 335 | 1 497 | 30 134 |
| 16 | 164,2 | 66,4 | 6 638 | 24 786 | 2 571 | 52 111 |
| 24 | 359,8 | 146,4 | 14 640 | 54 657 | 5 644 | 114 923 |

Observé : à η = 1/L le nombre d'itérations suit L/λ_min(H*) (rapport 44,3 mesuré entre s = 24 et s = 1 pour 44,0 sur L/λ_min), pas κ(H*) : à s = 1, 2, 4 κ(H*) reste ≈ 21 alors que les itérations doublent. La loi (1−1/κ(H*))^k du protocole sous-estime d'un facteur 4 à 10 ; la loi (1−λ_min/L)^{2k} surestime d'un facteur ≈ 2,1 (constant) car la composante lente ne porte qu'une part de l'écart initial.

## H5 — scipy
Tableau : `h5_reference.md` (pas de figure)
| méthode | itér. | éval. f | éval. ∇f | ‖w−w*‖ | test | temps |
|---|---|---|---|---|---|---|
| L-BFGS-B, gradient dual | 31 | 33 | 33 | 1,3·10⁻⁷ | 98,2 % | 0,42 s |
| L-BFGS-B, gradient analytique | 31 | 33 | 33 | 1,3·10⁻⁷ | 98,2 % | 0,01 s |
| descente η = 1/L (→ 10⁻⁶·f*), gradient dual | 1 234 | 1 235 | 1 234 | 4,1·10⁻³ | 98,2 % | 15,2 s |
| descente η = 1/L (→ 10⁻⁶·f*), gradient analytique | 1 234 | 1 235 | 1 234 | 4,1·10⁻³ | 98,2 % | 0,19 s |
| descente η = 1/L, 20 000 it., analytique | 20 000 | 20 001 | 20 000 | 5,0·10⁻¹⁴ | 98,2 % | 3,5 s |

Observé : toutes les méthodes donnent la même exactitude test (98,2 %) ; L-BFGS-B a besoin de 37× moins d'évaluations de gradient que la descente à 1/L ; le gradient dual coûte ≈ 80× le gradient analytique (≈ 12 ms contre ≈ 0,15 ms).

## Notes techniques
- `experiences/_commun.py` fournit `descente_rapide` (même itération que `descente.descente`, mais perte et gradient partagent Xw, ≈ 5× plus rapide) ; `verifier_coherence()` contrôle l'accord avec `logistique.perte` / `gradient_analytique` (< 10⁻¹³). Les balayages et dichotomies H3/H4 l'utilisent ; H5 utilise `descente.descente`.
- Aucun bug trouvé dans `src/` ; aucun fichier de `src/` modifié.
