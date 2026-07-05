# Sélection du meilleur modèle — v2

**Meilleur run** : `byt5_small_multistage_run2_C2a`

| Indicateur | Valeur |
|---|---|
| Modèle | `google/byt5-small` |
| WER validation | **0.1387** |
| CER validation | 0.0454 |
| Exact match | 0.342 |
| Lexical dataset size | 50k |
| Checkpoint | `/Users/leapercheron/Master/Semestre_2/uce application APS/projet_steno/Projet_AMS/models/byt5_small_multistage_run2/best_checkpoint` |

## Qualité

**Correct.** WER entre 0.30 et 0.50 — bonne baseline.

## Décision vs run1 (WER 0.1476)

**Run2 meilleur que run1** (ΔWER = -0.0089). Utiliser run2 pour l'évaluation finale.

> Le test final (`test_seq2seq.csv`) sera évalué uniquement avec le meilleur checkpoint retenu.
