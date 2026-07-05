# Rapport d'évaluation finale — Test Set

## 1. Configuration

| Paramètre | Valeur |
|---|---|
| Checkpoint | `/Users/leapercheron/Master/Semestre_2/uce application APS/projet_steno/Projet_AMS/models/byt5_small_multistage_run2_final/best_checkpoint` |
| Test set | `/Users/leapercheron/Master/Semestre_2/uce application APS/projet_steno/Projet_AMS/data/splits/test_seq2seq.csv` |
| Taille du test | 5,000 paires |
| Device | `mps` |
| Durée évaluation | 0h50m48s |

## 2. Résultats finaux

| Métrique | Valeur |
|---|---|
| **WER final** | **0.1249** |
| CER final | 0.0376 |
| Exact match | 1,820 / 5,000 (36.40%) |
| Longueur moy. prédiction (mots) | 11.63 |
| Longueur moy. référence (mots) | 11.70 |

## 3. Distribution des types d'erreur

| Type | N | % |
|---|---|---|
| mixed_errors | 3110 | 62.2% |
| exact_match | 1820 | 36.4% |
| substitution | 69 | 1.4% |
| truncation | 1 | 0.0% |

## 4. Erreurs fréquentes observées

Les erreurs sont mixtes (substitutions + insertions/suppressions), suggérant que le modèle reconnaît partiellement les patterns mais manque de vocabulaire sténo spécialisé.

## 5. Exemples de bonnes prédictions

  - **Sténo** : `L PR MYE OD YE TI$ MA YEUL T* LA MI SYO# E T* RA# KO# TRE S F*EI KUL S`
    **Réf**   : le premier objectif majeur de la mission est de rencontrer ce véhicule cible
    **Préd**  : le premier objectif majeur de la mission est de rencontrer ce véhicule cible
  - **Sténo** : `LA RE$ P*LID T*U FUL TUL PT E O YAL T*UI I# KO NU`
    **Réf**   : la responsabilité du futur président est aujourd'hui inconnue
    **Préd**  : la responsabilité du futur président est aujourd'hui inconnue
  - **Sténo** : `A# TA# K RO MA# SYEL EL E KRI F*I TROI LI F*R`
    **Réf**   : en tant que romancière elle écrivit trois livres
    **Préd**  : en tant que romancière elle écrivit trois livres

## 6. Exemples d'erreurs typiques

  - **Sténo** : `A# U# TD SPE SFI( E LE( TRO NI( E TE LE KMU E KRE E RA# PLA SE A# PAL `
    **Réf**   : en un département spécifique électronique et télécommunications est créé remplacé en par le département ente énergie nucléaire télécommunications électronique
    **Préd**  : en un département spécifique électronique était les communaux et créés remplacé en par le département en département en département en département en département en département en département en département en département en département en *(WER=1.2632)*
  - **Sténo** : `RE F*LU( RE PU P*LI( MO NAL SKI E A# PIL`
    **Réf**   : révolutions républiques monarchies et empires
    **Préd**  : révolution république monarchie est empire *(WER=1.0)*
  - **Sténo** : `KAL FOUL E POI# TF*U`
    **Réf**   : carrefours et points de vue
    **Préd**  : calfour est point devu *(WER=1.0)*

## 7. Évaluation qualitative

**Très bon.** WER < 0.20 : le modèle produit des transcriptions très proches de la référence. Résultat de qualité production.
