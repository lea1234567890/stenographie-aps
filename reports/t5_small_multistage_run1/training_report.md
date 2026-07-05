# Rapport d'entraînement — t5_small_multistage_run1

## 1. Configuration

| Paramètre | Valeur |
|---|---|
| Modèle | `google-t5/t5-small` |
| Paramètres | 60,506,624 |
| Device | `mps` |
| Durée totale | 4h39m28s |

## 2. Stage 1 — Préentraînement lexical

| Indicateur | Valeur |
|---|---|
| Train lexical | 1,000 paires |
| Époques | 5 |
| Meilleur WER lexical | 0.9311 |
| Durée | 0h24m32s |

### Historique stage 1

| Époque | Train Loss | Eval Loss | Eval WER |
|---|---|---|---|
| 1.0 | 6.8693 | 2.2818 | 0.979 |
| 2.0 | 4.9011 | 1.9627 | 0.9482 |
| 3.0 | 4.3738 | 1.8192 | 0.9399 |
| 4.0 | 4.101 | 1.7547 | 0.9326 |
| 5.0 | 3.945 | 1.7356 | 0.9311 |

## 3. Stage 2 — Fine-tuning phrase

| Indicateur | Valeur |
|---|---|
| Train phrase | 1,000 paires (valid) |
| Époques | 8 |
| Meilleur WER phrase (valid) | **0.4450** |
| CER phrase (valid) | 0.3140 |
| Exact match | 19 / 1,000 (1.90%) |
| Durée | 4h14m55s |

### Historique stage 2

| Époque | Train Loss | Eval Loss | Eval WER |
|---|---|---|---|
| 1.0 | 5.8744 | 1.8834 | 0.7096 |
| 2.0 | 4.2266 | 1.5431 | 0.6152 |
| 3.0 | 3.6348 | 1.3747 | 0.5535 |
| 4.0 | 3.2639 | 1.2629 | 0.5022 |
| 5.0 | 3.0196 | 1.1933 | 0.4789 |
| 6.0 | 2.8499 | 1.1518 | 0.457 |
| 7.0 | 2.7403 | 1.1236 | 0.4475 |
| 8.0 | 2.675 | 1.1151 | 0.445 |

## 4. Distribution des erreurs

| Type | N | % |
|---|---|---|
| mixed_errors | 702 | 70.2% |
| substitution | 279 | 27.9% |
| exact_match | 19 | 1.9% |

## 5. Évaluation qualitative

**Correct.** WER entre 0.30 et 0.50 — bonne baseline multistage. Un corpus plus grand ou t5-base améliorerait encore.
