# Sélection du meilleur modèle

**Meilleur run** : `byt5_small_multistage_run1`

| Indicateur | Valeur |
|---|---|
| Modèle | `google/byt5-small` |
| WER validation | **0.1476** |
| CER validation | 0.0482 |
| Exact match | 29.60% |
| Checkpoint | `/Users/leapercheron/Master/Semestre_2/uce application APS/projet_steno/Projet_AMS/models/byt5_small_multistage_run1/best_checkpoint` |

## Décision

**Excellent.** WER < 0.30 — le modèle transcrit fidèlement. Prêt pour l'évaluation finale sur le test.

> Le test final (`test_seq2seq.csv`) sera évalué uniquement avec ce checkpoint.
