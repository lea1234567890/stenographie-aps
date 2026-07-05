# Rapport d'entraînement — Étape 5 (T5-small)

## 1. Configuration

| Paramètre | Valeur |
|---|---|
| Modèle | `google-t5/t5-small` |
| Train | 6,001 paires |
| Validation | 1,000 paires |
| Device | `mps` |
| Époques demandées | 8 |
| Époques complétées | 8 |
| Learning rate | 0.0001 |
| Batch size | 4 |
| Weight decay | 0.01 |
| Early stopping patience | 2 |
| Durée entraînement | 5h50m56s |

## 2. Historique d'entraînement

| Époque | Train Loss | Eval Loss | Eval WER |
|---|---|---|---|
| 1.0 | 6.7863 | 2.3649 | 0.8564 |
| 2.0 | 4.9044 | 1.8579 | 0.6845 |
| 3.0 | 4.1439 | 1.6146 | 0.6038 |
| 4.0 | 3.69 | 1.4727 | 0.56 |
| 5.0 | 3.4045 | 1.3849 | 0.5415 |
| 6.0 | 3.2057 | 1.3314 | 0.5137 |
| 7.0 | 3.0811 | 1.2977 | 0.5107 |
| 8.0 | 3.0077 | 1.2873 | 0.5009 |

## 3. Stabilité de l'entraînement

Entraînement **instable** : forte variance du WER validation.

## 4. Résultats sur la validation

| Indicateur | Valeur |
|---|---|
| Meilleur WER validation | **0.5009** |
| Meilleure époque | 8.0 |
| WER final (après entraînement) | 0.5009 |
| Exact match | 13 / 1,000 (1.3%) |

## 5. Distribution des types d'erreur

| Type | N | % |
|---|---|---|
| mixed_errors | 626 | 62.6% |
| substitution | 359 | 35.9% |
| exact_match | 13 | 1.3% |
| truncation | 2 | 0.2% |

## 6. Exemples de bonnes prédictions

  - **Sténo** : `IL A PU LYE T* NO# P*REU OU F*A Y E AL TI(`
    **Réf** : il a publié de nombreux ouvrages et articles
    **Préd** : il a publié de nombreux ouvrages et articles
  - **Sténo** : `A PRE LA SKO#D K*EL MO# T*YAL`
    **Réf** : après la seconde guerre mondiale
    **Préd** : après la seconde guerre mondiale
  - **Sténo** : `LA RLI YO# PRI# SI PAL E L KA TO LI SI$`
    **Réf** : la religion principale est le catholicisme
    **Préd** : la religion principale est le catholicisme

## 7. Exemples d'erreurs typiques

  - **Sténo** : `S SPOL E P*A TI S*E P*A$ KED P*AL S KI SI KNI FI LI TE RALD(`
    **Réf** : ce sport est baptisé basket-ball ce qui signifie littéralement en anglais ballon panier
    **Préd** : ce sport est baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé baptisé b *(WER=2.0769)*
  - **Sténo** : `OL T*E SA# TYE P*A TU A# TR TYI# A F*E( SIL F*I PYEL P*RO SO`
    **Réf** : hors des sentiers battus entretiens avec sylvie pierre-brossolette avec sylvie pierre-brossolette hachette littératures
    **Préd** : ordre de sécurité baptisé en trêve à sulfide brique brique avec sulfide brique brique brique brique brique brique brique brique brique brique brique brique brique cachetré *(WER=1.9231)*
  - **Sténo** : `LI TE RA TUL A# K*LE$ E A# K*LE KMFRLEUL$( A# SYI#`
    **Réf** : littératures anglaises et anglais ancien
    **Préd** : lignée en gloire et en gloire en gloire *(WER=1.4)*

## 8. Décision finale

**Modèle partiellement exploitable.** WER validation entre 0.30 et 0.60. Acceptable pour une première baseline. Envisager plus d'époques ou un modèle plus grand pour améliorer.
