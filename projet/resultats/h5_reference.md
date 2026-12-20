w* : Newton polis, f* = 0.0974736471. Descente arrêtée dès f − f* ≤ 10⁻⁶·f*. La perte f est évaluée à chaque itération par la descente maison.

| méthode | itérations | éval. f | éval. ∇f | f finale | ‖w − w*‖ | exactitude test | temps (s) |
|---|---|---|---|---|---|---|---|
| L-BFGS-B, gradient dual | 31 | 33 | 33 | 0.0974736471 | 1.32e-07 | 98.2% | 0.42 |
| L-BFGS-B, gradient analytique | 31 | 33 | 33 | 0.0974736471 | 1.32e-07 | 98.2% | 0.01 |
| descente η = 1/L, gradient dual | 1234 | 1235 | 1234 | 0.0974737442 | 4.12e-03 | 98.2% | 15.15 |
| descente η = 1/L, gradient analytique | 1234 | 1235 | 1234 | 0.0974737442 | 4.12e-03 | 98.2% | 0.19 |
| descente η = 1/L, 20 000 it., gradient analytique | 20000 | 20001 | 20000 | 0.0974736471 | 5.00e-14 | 98.2% | 3.51 |
