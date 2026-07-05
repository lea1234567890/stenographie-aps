# Rapport d'amélioration — Étape 7

## Leaderboard (trié par WER validation)

| Run | Modèle | Stage1 Lexical | Stage2 Phrase | WER valid | CER valid | Exact Match |
|---|---|---|---|---|---|---|
| byt5_small_multistage_run1 | `google/byt5-small` | oui | oui | **0.1476** | 0.0482 | 29.60% |
| t5_small_multistage_run1 | `google-t5/t5-small` | oui | oui | **0.4450** | 0.3140 | 1.90% |
| baseline_t5_small_run1 | `google-t5/t5-small` | non | oui | **0.5009** | n/a | n/a |

## Analyse

- **t5_small_multistage_run1** vs baseline : ΔWER = -0.0559 (amélioration)
- **byt5_small_multistage_run1** vs baseline : ΔWER = -0.3533 (amélioration)

