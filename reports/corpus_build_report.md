# Rapport de construction du corpus — Étape 3

## 1. Vue d'ensemble

| Indicateur | Valeur |
|---|---|
| Phrases Wikipedia lues | 5,000 |
| Phrases testées après préfiltrage | 2,018 |
| Paires converties avec succès | 297 |
| Phrases rejetées (total) | 4,703 |
| Lexique canonique (entrées) | 187,880 |
| dont expressions multi-mots | 3,396 |

## 2. Raisons de rejet

| Raison | Nombre |
|---|---|
| Couverture < 0.9 | 2,345 |
| Trop courte (< 5 tokens) | 0 |
| Trop longue (> 20 tokens) | 637 |
| Structure bruitée (|, --, _, \n) | 0 |
| Token(s) non résolu(s) en sténo | 1,721 |
| Vide après normalisation | 0 |

## 3. Qualité du corpus candidat

| Indicateur | Valeur |
|---|---|
| Longueur moyenne FR (tokens) | 10.20 |
| Longueur moyenne sténo (unités) | 9.73 |

## 4. Tokens non résolus (top 15)

  1. `le` (952 occurrences)
  2. `les` (600 occurrences)
  3. `dans` (248 occurrences)
  4. `sa` (71 occurrences)
  5. `d'un` (45 occurrences)
  6. `entre` (45 occurrences)
  7. `d'une` (31 occurrences)
  8. `être` (26 occurrences)
  9. `n'est` (22 occurrences)
  10. `qu'il` (21 occurrences)
  11. `d'autres` (18 occurrences)
  12. `l'état` (16 occurrences)
  13. `quatre` (15 occurrences)
  14. `s'agit` (14 occurrences)
  15. `temps` (14 occurrences)

## 5. Exemples de paires converties

  - **FR** : il a influencé aussi un certain nombre de linguistes étrangers
    **Sténo** : `IL A I# FLU A# SE O SI U# SEL TI# NO# PR T* LI# K*UI$D E TRA# YE`
    _(tokens : 10, unités sténo : 9)_
  - **FR** : la classification des groupes finis est une vaste question encore objet de recherche
    **Sténo** : `LA KLA SFI KA( T*$ K*ROUD FNI E U#( F*A$D KE$ TYO A# KOL OD YE T* R SKEL$(`
    _(tokens : 13, unités sténo : 13)_
  - **FR** : un groupe est ainsi incarné par des transformations géométriques simples
    **Sténo** : `U# K*ROUD E I# SI I# KAL NE PAL T*$ TRA# SFOL MA( YE O ME TRI( SI# PL`
    _(tokens : 10, unités sténo : 10)_
  - **FR** : par exemple la topologie algébrique utilise des objets algébriques pour son étude
    **Sténo** : `PAL E( SAD LA TO PO LO YI AL YE P*RI( U TLI$ T*$ OD YE AL YE P*RI( POUL SO# E TUD`
    _(tokens : 12, unités sténo : 11)_
  - **FR** : ce mot donne algorithme en français en
    **Sténo** : `S MO T*O N AL K*O RID A# FRA# SE A#`
    _(tokens : 7, unités sténo : 7)_
  - **FR** : en algorithmique on trouve souvent des complexités du type
    **Sténo** : `A# AL K*O RID MI( O# TROU$ SOU F*A# T*$ KO# PLE( SID T*U TID`
    _(tokens : 9, unités sténo : 9)_
  - **FR** : elle explique pourquoi certains algorithmes analysés comme inefficaces autrement sont en fait efficaces en pratique
    **Sténo** : `EL E( SPLI( POUL KOI SEL TI# AL K*O RID A NA LI S*E KO#( I NE FI KA$ O TR MA# SO# A# FE E FI KA$ A# PRA TI(`
    _(tokens : 15, unités sténo : 14)_
  - **FR** : si aucun candidat ne récolte plus de des votes alors un deuxième tour est organisé
    **Sténo** : `SI O KU# KA# T*I T*A N RE KOLD PLU$ T* T*$ F*OD A LOL U# T*EU S*YE#( TOUL E OL K*A NI S*E`
    _(tokens : 15, unités sténo : 15)_
  - **FR** : tous les deux sont issus du parti justicialiste péroniste
    **Sténo** : `TOU LE T*EU SO# I SU T*U PAL TI YU$ TI SYA LI$D PE RO NI$D`
    _(tokens : 9, unités sténo : 7)_
  - **FR** : elle participe ainsi à la guerre civile irlandaise de à
    **Sténo** : `EL PAL TI SID I# SI A LA K*EL SF*IL IL LA# T*E$ T* A`
    _(tokens : 10, unités sténo : 9)_

## 6. Paramètres appliqués

- Couverture minimale (étape 2b) : `0.9`
- Longueur minimale : `5` tokens
- Longueur maximale : `20` tokens
- Stratégie de conversion : longest-match gauche → droite (jusqu'à 6-grammes)
- Critère de validation : `unknown_count == 0`

## 7. Conclusion

**Corpus insuffisant** — envisager une étape 3b d'enrichissement (plus d'articles Wikipedia ou seuils assouplis).
