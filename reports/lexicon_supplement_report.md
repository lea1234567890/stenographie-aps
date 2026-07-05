# Rapport du supplément lexical — Étape 3b

## 1. Vue d'ensemble

| Indicateur | Valeur |
|---|---|
| Candidats examinés | 117 |
| Mots acceptés (supplément strict) | **8** |
| Mots rejetés (preuves insuffisantes) | 109 |
| Occurrences récupérées (total) | 1,843 |

## 2. Méthode d'inférence

- **Condition 1** : l'entrée multi-mots a autant d'unités sténo que de mots français
- **Condition 2** : tous les autres mots ont un sténo 1-unité connu et correspondant à la position
- **Condition 3** : le sténo proposé est lui-même 1 unité (pas d'espace)
- **Condition 4** : au moins `3` preuves indépendantes, toutes cohérentes
- **Algorithme** : multi-passes (les mots acceptés à la passe k alimentent la passe k+1)

## 3. Supplément strict accepté

| Mot | Sténo | Preuves | Passe | Occurrences | Exemples |
|---|---|---|---|---|---|
| `le` | `L` | 13 | Pass 1 | 952 | `sur le plan du`, `le pire` |
| `les` | `LE` | 15 | Pass 1 | 600 | `les miens`, `les taux` |
| `dans` | `T*A#` | 4 | Pass 2 | 248 | `jusque dans`, `dans le même temps` |
| `temps` | `TA#` | 8 | Pass 1 | 14 | `plein temps`, `à temps plein` |
| `prix` | `PRI` | 6 | Pass 1 | 12 | `bas prix`, `à vil prix` |
| `jour` | `YOUL` | 4 | Pass 1 | 9 | `mis à jour`, `jour j` |
| `d'or` | `T*OL` | 3 | Pass 2 | 5 | `pièce d'or`, `pièces d'or` |
| `d'eau` | `T*O` | 5 | Pass 1 | 3 | `voie d'eau`, `cours d'eau` |

## 4. Intégration

Les mots ci-dessus sont ajoutés au lexique canonique pour former `lexicon_augmented.csv`.
Seules les expressions multi-mots du lexique du prof servent de base d'inférence.
Aucune heuristique phonétique ou statistique n'est utilisée.
