# Rapport de split — Étape 4

## 1. Vue d'ensemble

| Ensemble | Taille | % du corpus |
|---|---|---|
| Train | 6,001 | 50.0% |
| Validation | 1,000 | 8.3% |
| Test | 5,000 | 41.7% |
| **Total** | **12,001** | 100% |

Confirmation test = 5,000 phrases (imposé = 5,000) : **OK**

## 2. Contrôle des doublons entre splits

Aucun chevauchement entre les splits.

| Paire de splits | Doublons |
|---|---|
| train ∩ valid | 0 |
| train ∩ test  | 0 |
| valid ∩ test  | 0 |

## 3. Distribution des longueurs

### Train

| Bin | N | % |
|---|---|---|
| 5-7 | 1,205 | 20.1% |
| 8-10 | 1,346 | 22.4% |
| 11-13 | 1,378 | 23.0% |
| 14-16 | 1,076 | 17.9% |
| 17-20 | 996 | 16.6% |

### Validation

| Bin | N | % |
|---|---|---|
| 5-7 | 201 | 20.1% |
| 8-10 | 224 | 22.4% |
| 11-13 | 230 | 23.0% |
| 14-16 | 179 | 17.9% |
| 17-20 | 166 | 16.6% |

### Test

| Bin | N | % |
|---|---|---|
| 5-7 | 1,004 | 20.1% |
| 8-10 | 1,121 | 22.4% |
| 11-13 | 1,149 | 23.0% |
| 14-16 | 897 | 17.9% |
| 17-20 | 829 | 16.6% |

## 4. Articles distincts par split

| Split | Articles distincts |
|---|---|
| Train | 718 |
| Valid | 392 |
| Test  | 694 |

## 5. Qualité des splits

| Split | Longueur moy. FR | Longueur moy. sténo |
|---|---|---|
| Train | 11.71 | 11.23 |
| Valid | 11.7 | 11.21 |
| Test  | 11.69 | 11.2 |

## 6. Paramètres du split

- `random_state = 42`
- Stratification : `num_fr_tokens_bin` (5-7, 8-10, 11-13, 14-16, 17-20)
- Méthode : `sklearn.model_selection.train_test_split` (deux passes)

## 7. Conclusion

Le split est reproductible, stratifié et sans aucun chevauchement.
Les fichiers `*_seq2seq.csv` sont prêts pour l'entraînement.
