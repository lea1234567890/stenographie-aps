# Rapport de production — ByT5-small run2 final

## 1. Contexte

Ce run de production entraîne le modèle gagnant sur **train + valid** (sans utiliser le test), pour maximiser les données d'entraînement avant l'évaluation finale.

## 2. Configuration

| Paramètre | Valeur |
|---|---|
| Modèle | `google/byt5-small` |
| Variant gagnant | `C2a` |
| WER gagnant (sur valid) | 0.1387 |
| Amélioration vs run1 | -0.0089 |
| Stage 1 lexical | 50k paires, 5 époques max |
| Stage 2 phrase | train+valid = 7001 paires, 8 époques |
| Learning rate phase 2 | 0.0001 |
| WER approximatif sur trainval | ~0.0690 (overfitting attendu) |

## 3. Checkpoint de production

`/Users/leapercheron/Master/Semestre_2/uce application APS/projet_steno/Projet_AMS/models/byt5_small_multistage_run2_final/best_checkpoint`

## 4. Prochaine étape

Ce checkpoint est prêt pour l'évaluation finale sur `test_seq2seq.csv`.

```bash
python src/evaluate_on_test.py  # adapter CKPT_DIR si nécessaire
```

> **Important** : le test n'a pas été utilisé pour entraîner ce modèle.
