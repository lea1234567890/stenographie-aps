# Rapport d'entraînement — byt5_small_multistage_run2_C2a

## 1. Configuration

| Paramètre | Valeur |
|---|---|
| Modèle | `google/byt5-small` |
| Paramètres | 299,637,760 |
| Device | `mps` |
| Durée totale | 8h58m14s |

## 2. Stage 1 — Préentraînement lexical

| Indicateur | Valeur |
|---|---|
| Train lexical | 1,000 paires |
| Époques | 5 |
| Meilleur WER lexical | 0.6485 |
| Durée | 4h35m39s |

### Historique stage 1

| Époque | Train Loss | Eval Loss | Eval WER |
|---|---|---|---|
| 1.0 | 1.5213 | 0.2525 | 0.7296 |
| 2.0 | 0.5536 | 0.2146 | 0.6906 |
| 3.0 | 0.4599 | 0.1951 | 0.6639 |
| 4.0 | 0.4106 | 0.1883 | 0.6515 |
| 5.0 | 0.378 | 0.1876 | 0.6485 |

## 3. Stage 2 — Fine-tuning phrase

| Indicateur | Valeur |
|---|---|
| Train phrase | 1,000 paires (valid) |
| Époques | 8 |
| Meilleur WER phrase (valid) | **0.1387** |
| CER phrase (valid) | 0.0454 |
| Exact match | 342 / 1,000 (34.20%) |
| Durée | 4h22m34s |

### Historique stage 2

| Époque | Train Loss | Eval Loss | Eval WER |
|---|---|---|---|
| 1.0 | 0.7096 | 0.1272 | 0.2683 |
| 2.0 | 0.3294 | 0.0979 | 0.2044 |
| 3.0 | 0.2526 | 0.084 | 0.1757 |
| 4.0 | 0.211 | 0.077 | 0.1573 |
| 5.0 | 0.1818 | 0.0734 | 0.1505 |
| 6.0 | 0.1631 | 0.0723 | 0.1471 |
| 7.0 | 0.1499 | 0.0705 | 0.1387 |
| 8.0 | 0.1421 | 0.0702 | 0.1412 |

## 4. Distribution des erreurs

| Type | N | % |
|---|---|---|
| mixed_errors | 644 | 64.4% |
| exact_match | 342 | 34.2% |
| substitution | 13 | 1.3% |
| truncation | 1 | 0.1% |

## 5. Évaluation qualitative

**Excellent.** WER < 0.30 — le modèle transcrit fidèlement. Prêt pour l'évaluation finale sur le test.
