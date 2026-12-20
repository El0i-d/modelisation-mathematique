# Protocole — « Jusqu'où peut-on pousser le pas ? »

## Question

Une régression logistique est entraînée par descente de gradient à pas fixe η,
le gradient étant calculé par des nombres duaux écrits à la main. Peut-on
**prédire depuis le spectre des données** le pas au-delà duquel la descente
cesse de converger, et que coûte un mauvais conditionnement ?

## Cadre

- Données : `load_breast_cancer` (569 tumeurs, 30 variables), colonne de biais
  ajoutée (d = 31), découpage apprentissage/test 80/20 stratifié, graine 0
  (n = 455 en apprentissage).
- Perte : f(w) = moyenne(log(1 + e^{Xw}) − y·Xw) + (λ/2)‖w‖², λ = 10⁻².
- **Pourquoi λ > 0** (constaté, pas supposé) : sans régularisation, l'ensemble
  d'apprentissage standardisé est linéairement séparable. L-BFGS-B amène la
  perte à 8,6·10⁻¹³ avec ‖w‖ ≈ 2·10⁴ : il n'existe pas de minimum, et la
  hessienne « à l'optimum » vaut 10⁻¹¹. Toute la question du seuil s'évanouit.
  Avec λ, f est λ-fortement convexe et le minimum w* existe.
- Optimum de référence f* : `scipy.optimize.minimize` (L-BFGS-B, tolérances
  serrées). « Converger » = atteindre f − f* ≤ 10⁻⁶·f* dans le budget
  d'itérations.

## Hypothèses et expériences

**H1 — Le gradient dual est exact, la différence finie non.**
Mesure : écart max entre gradient dual et gradient analytique Xᵀ(σ(Xw) − y)/n + λw,
puis écart entre différence centrée et analytique pour h de 10⁻¹ à 10⁻¹⁴.
Attendu : écart dual ~10⁻¹⁶ (quelques ulps, pas forcément 0 car l'ordre des
opérations diffère) ; courbe en V pour la différence finie, minimum vers
h ≈ ε^{1/3}. *Figure : erreur vs h (log-log), droite horizontale pour le dual.*

**H2 — Le pas sûr se lit sur σ_max(X).**
Comme σ'(z) ≤ 1/4, ∇²f ≼ XᵀX/(4n) + λI, donc L = σ_max(X)²/(4n) + λ et η < 2/L
garantit la convergence. σ_max par puissance itérée maison, comparée à
`np.linalg.svd`. Mesure : écart relatif, nombre d'itérations, vitesse de
convergence comparée à (σ₂/σ₁)² par itération.
*Tableau : σ_max maison / SVD / écart / itérations, données brutes et standardisées.
Figure : erreur de l'estimation vs itération, avec la pente (σ₂/σ₁)².*

**H3 — Le vrai seuil est bien plus grand que 2/L.**
La borne 1/4 n'est atteinte qu'en z = 0. Au point de départ w = 0 elle l'est
exactement (H(0) = XᵀX/(4n) + λI), mais à l'optimum la plupart des exemples sont
bien classés et σ(1 − σ) y est petit. Prédiction affinée : le seuil réel est
2/λ_max(∇²f(w*)), condition de stabilité locale de w ↦ w − η∇f(w).
Mesure : seuil réel par dichotomie sur η, pour plusieurs budgets d'itérations.
*Tableau : 2/L, 2/λ_max(H*), seuil mesuré. Figure : f − f* final vs η/L sur une
grille, avec les deux prédictions en verticales ; zoom au-delà du seuil
(oscillations, cycles ?) en lien avec la cascade de bifurcations du TP3.*

**H4 — Le conditionnement fixe la vitesse.**
Données brutes (échelles de 10⁻³ à 4·10³) contre standardisées. Mesure : κ(XᵀX),
κ(∇²f(w*)), nombre d'itérations à η = 1/L pour atteindre f − f* ≤ 10⁻⁶·f*,
comparé à la loi (1 − 1/κ)^k avec κ = L/λ (borne) et κ(H*) (local).
*Figure : f − f* vs k (log), brut et standardisé, avec les droites théoriques.*

**H5 — Référence scipy.**
L-BFGS-B avec le gradient dual comme `jac`. Mesure : même solution (‖w − w*‖),
nombre d'évaluations contre nombre d'itérations de la descente, exactitude
sur le test. *Tableau : méthode / itérations / évaluations / f / exactitude.*

## Premiers chiffres (données standardisées, λ = 10⁻²)

| grandeur | valeur |
|---|---|
| σ_max(X), puissance itérée (18 itérations) vs SVD | 77,72692306, écart 1·10⁻¹³ |
| L = σ²/(4n) + λ | 3,3295 |
| pas sûr prédit 2/L | 0,6007 |
| λ_max(H*) | 0,2182 |
| prédiction locale 2/λ_max(H*) | 9,164 |
| seuil mesuré (dichotomie, 20 000 itérations) | [9,164 ; 9,171] |
| κ(XᵀX) brut / standardisé | 3,8·10¹² / 1,0·10⁵ |
| κ(H*) brut / standardisé | 3,9·10⁶ / 21,8 |
| itérations à η = 1/L jusqu'à 10⁻⁶·f* : standardisé / brut | 1 234 / non atteint en 20 000 |
| exactitude test (L-BFGS-B) : standardisé / brut | 98,2 % / 94,7 % |

## Limites connues dès maintenant

- Le seuil mesuré dépend du budget d'itérations (9,185 à 2 000 itérations,
  9,171 à 20 000) : il approche 2/λ_max(H*) par au-dessus.
- Au-delà du seuil, la perte finale n'est pas monotone en η (cycles probables) :
  la dichotomie suppose une frontière unique, à vérifier sur une grille.
- λ est un choix ; le rapport seuil réel / 2/L en dépend (≈ 25 avec λ = 10⁻³,
  ≈ 5,7 avec λ = 10⁻¹).
- Le gradient dual coûte d passes (mode direct) : ~10 ms par gradient ici,
  d'où l'usage du gradient analytique, vérifié égal, pour les longues descentes.
