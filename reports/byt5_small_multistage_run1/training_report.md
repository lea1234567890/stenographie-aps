# Rapport d'entraînement — byt5_small_multistage_run1

## 1. Configuration

| Paramètre | Valeur |
|---|---|
| Modèle | `google/byt5-small` |
| Paramètres | 299,637,760 |
| Device | `mps` |
| Durée totale | 9h12m52s |

## 2. Stage 1 — Préentraînement lexical

| Indicateur | Valeur |
|---|---|
| Train lexical | 1,000 paires |
| Époques | 5 |
| Meilleur WER lexical | 0.7273 |
| Durée | 4h56m22s |

### Historique stage 1

| Époque | Train Loss | Eval Loss | Eval WER |
|---|---|---|---|
| 1.0 | 2.5307 | 0.3579 | 0.7923 |
| 2.0 | 0.7851 | 0.3056 | 0.7781 |
| 3.0 | 0.6523 | 0.2809 | 0.7458 |
| 4.0 | 0.5824 | 0.2707 | 0.7312 |
| 5.0 | 0.5413 | 0.269 | 0.7273 |

## 3. Stage 2 — Fine-tuning phrase

| Indicateur | Valeur |
|---|---|
| Train phrase | 1,000 paires (valid) |
| Époques | 8 |
| Meilleur WER phrase (valid) | **0.1476** |
| CER phrase (valid) | 0.0482 |
| Exact match | 296 / 1,000 (29.60%) |
| Durée | 4h16m29s |

### Historique stage 2

| Époque | Train Loss | Eval Loss | Eval WER |
|---|---|---|---|
| 1.0 | 0.8796 | 0.1546 | 0.3026 |
| 2.0 | 0.4197 | 0.1191 | 0.245 |
| 3.0 | 0.3208 | 0.1 | 0.2011 |
| 4.0 | 0.2677 | 0.0921 | 0.1791 |
| 5.0 | 0.2332 | 0.0877 | 0.1698 |
| 6.0 | 0.2108 | 0.0834 | 0.1587 |
| 7.0 | 0.1933 | 0.0823 | 0.1507 |
| 8.0 | 0.1825 | 0.0819 | 0.1476 |

## 4. Distribution des erreurs

| Type | N | % |
|---|---|---|
| mixed_errors | 685 | 68.5% |
| exact_match | 296 | 29.6% |
| substitution | 19 | 1.9% |

## 5. Évaluation qualitative

**Excellent.** WER < 0.30 — le modèle transcrit fidèlement. Prêt pour l'évaluation finale sur le test.
