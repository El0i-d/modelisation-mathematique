"""Lance toutes les expériences (en parallèle) ; figures et tableaux dans projet/resultats/."""

import os
import subprocess
import sys
import time
from pathlib import Path

ICI = Path(__file__).resolve().parent
SCRIPTS = ["h1_gradient", "h2_spectre", "h3_seuil", "h3_cycles", "h4_conditionnement", "h5_reference"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    env = {"PYTHONIOENCODING": "utf-8"}
    procs = {s: subprocess.Popen([sys.executable, str(ICI / f"{s}.py")], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 env={**os.environ, **env}) for s in SCRIPTS}
    echec = False
    for s, p in procs.items():
        sortie, _ = p.communicate()
        print(sortie, end="")
        if p.returncode:
            echec = True
            print(f"!! {s} a échoué (code {p.returncode})")
    print(f"Terminé en {time.time() - t0:.0f} s")
    sys.exit(1 if echec else 0)


if __name__ == "__main__":
    main()
