"""H3 bis — Au-delà du seuil : la descente cycle-t-elle, et dans quelle direction ?

Pour chaque pas η, on itère 10 000 fois puis on cherche la plus petite période p
telle que w_{k+p} = w_k (à 10⁻⁹ près, relativement à ‖w*‖) sur les 256 derniers
itérés. On mesure aussi quelle part de l'écart w − w* est portée par le vecteur
propre dominant v₁ de la hessienne H* : si la perte d'instabilité vient de la
seule direction v₁, cette part doit être proche de 1 juste au-dessus du seuil.
"""

from _commun import *

LAM = REGULARISATION
PAS = [9.0, 9.2, 9.4, 9.6, 9.8, 10.0, 10.5, 11.0, 12.0, 13.0]
ITERATIONS = 10_000
FENETRE = 256
PERIODE_MAX = 128


def iteres(X, y, pas):
    w = np.zeros(X.shape[1])
    derniers = []
    for k in range(ITERATIONS + FENETRE):
        _, g = perte_grad(w, X, y, LAM)
        w = w - pas * g
        if k >= ITERATIONS:
            derniers.append(w.copy())
    return np.array(derniers)


def periode(W, echelle):
    for p in range(1, PERIODE_MAX + 1):
        if np.max(np.linalg.norm(W[p:] - W[:-p], axis=1)) < 1e-9 * echelle:
            return p
    return None


def main():
    print("H3 bis — nature du régime au-delà du seuil")
    Xa, _, ya, _ = donnees()
    w_etoile, f_etoile = optimum(Xa, ya)
    valeurs, vecteurs = np.linalg.eigh(sp.hessienne(w_etoile, Xa, LAM))
    v1 = vecteurs[:, -1]
    seuil = 2 / valeurs[-1]
    echelle = np.linalg.norm(w_etoile)
    lignes = []
    for pas in PAS:
        W = iteres(Xa, ya, pas)
        ecarts = W - w_etoile
        normes = np.linalg.norm(ecarts, axis=1)
        if normes.max() < 1e-9 * echelle:
            regime, part, alternance = "converge (point fixe w*)", "—", "—"
        else:
            p = periode(W, echelle)
            regime = f"cycle de période {p}" if p else f"aucune période ≤ {PERIODE_MAX}"
            projections = ecarts @ v1
            part = f"{np.mean(np.abs(projections) / normes):.3f}"
            alternance = f"{np.mean(np.sign(projections[1:]) != np.sign(projections[:-1])):.2f}"
        lignes.append([f"{pas:.1f}", f"{pas / seuil:.3f}", regime,
                       f"{normes.mean():.2e}", part, alternance])
        print(f"  η = {pas:5.1f} : {regime}")
    ecrire_tableau(
        "h3_cycles",
        ["η", "η / (2/λmax(H*))", "régime (256 derniers itérés)", "‖w − w*‖ moyen",
         "part de l'écart sur v₁", "fréquence de changement de signe sur v₁"],
        lignes,
        f"Seuil local 2/λmax(H*) = {seuil:.4f}. Période cherchée jusqu'à {PERIODE_MAX}, "
        f"tolérance 1e-9·‖w*‖, après {ITERATIONS} itérations.")
    premiers_pas(Xa, ya, f_etoile)


def premiers_pas(X, y, f_etoile, pas=9.0):
    """Courbure locale λmax(H(w_k)) le long de la trajectoire, depuis w = 0."""
    w = np.zeros(X.shape[1])
    lignes = []
    for k in range(41):
        f, g = perte_grad(w, X, y, LAM)
        if k <= 4 or k % 5 == 0:
            lam_max = np.linalg.eigvalsh(sp.hessienne(w, X, LAM))[-1]
            lignes.append([str(k), sci(f - f_etoile), f"{lam_max:.3f}", f"{2 / lam_max:.2f}"])
        w = w - pas * g
    ecrire_tableau(
        "h3_premiers_pas", ["k", "f − f*", "λmax(H(w_k))", "2/λmax(H(w_k))"], lignes,
        f"Descente depuis w = 0 avec η = {pas} (au-dessus de 2/L, sous 2/λmax(H*)).")


if __name__ == "__main__":
    main()
