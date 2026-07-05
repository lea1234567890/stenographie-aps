# Rapport corpus v2 — Étape 3b

## Vue d'ensemble

| Indicateur | Valeur |
|---|---|
| Phrases Wikipedia lues | 5,000 |
| Après préfiltrage | 2,018 |
| Paires converties avec succès | **719** |
| Phrases rejetées | 4,281 |

## Raisons de rejet

| Raison | Nombre |
|---|---|
| Couverture < 0.9 | 2,345 |
| Trop courte | 0 |
| Trop longue | 637 |
| Structure bruitée | 0 |
| Token(s) non résolu(s) | 1,299 |

## Qualité

| Indicateur | Valeur |
|---|---|
| Longueur moyenne FR | 11.58 tokens |
| Longueur moyenne sténo | 11.14 unités |

## Tokens encore non résolus (top 10)

  1. `sa` (71)
  2. `d'un` (45)
  3. `entre` (45)
  4. `d'une` (31)
  5. `être` (26)
  6. `n'est` (22)
  7. `qu'il` (21)
  8. `d'autres` (18)
  9. `l'état` (16)
  10. `quatre` (15)

## Exemples de paires

  - **FR** : il a influencé aussi un certain nombre de linguistes étrangers
    **Sténo** : `IL A I# FLU A# SE O SI U# SEL TI# NO# PR T* LI# K*UI$D E TRA# YE`
  - **FR** : il a également été le premier à identifier le phénomène de la grammaticalisation
    **Sténo** : `IL A E K*ALD( E TE L PR MYE A I T*A# TFYE L FE NO ME# T* LA K*RA MA TI KA LI S*A(`
  - **FR** : ils sont aussi présents dans de nombreux domaines distincts
    **Sténo** : `IL$ SO# O SI PRE S*A# T*A# T* NO# P*REU T*O ME# T*I$ TI#`
  - **FR** : les nombres complexes sont aussi très utilisés ainsi que les rationnels
    **Sténo** : `LE NO# PR KO# PLE$( SO# O SI TRE U TLI S*E I# SI K LE RA SYO NEL`
  - **FR** : les propriétés géométriques de la structure permettent la démonstration de nombreux théorèmes
    **Sténo** : `LE PRO PRYED YE O ME TRI( T* LA SRU( TUL PEL MED LA T*E MO# STRA( T* NO# P*REU TE O RE#(`
  - **FR** : la classification des groupes finis est une vaste question encore objet de recherche
    **Sténo** : `LA KLA SFI KA( T*$ K*ROUD FNI E U#( F*A$D KE$ TYO A# KOL OD YE T* R SKEL$(`
  - **FR** : une méthode beaucoup plus puissante est nécessaire dans le cas général
    **Sténo** : `U#( ME TOD P*O KOU PLU$ PUI SA#D E NE SE SEL T*A# L KA YE NE RAL`
  - **FR** : un groupe est ainsi incarné par des transformations géométriques simples
    **Sténo** : `U# K*ROUD E I# SI I# KAL NE PAL T*$ TRA# SFOL MA( YE O ME TRI( SI# PL`
  - **FR** : les définitions officielles de certaines structures algébriques ont émergé au
    **Sténo** : `LE T*E FNI( O FI SYEL T* SEL TE# TRU( TUL AL YE P*RI( O# E MEL YE O`
  - **FR** : par exemple la topologie algébrique utilise des objets algébriques pour son étude
    **Sténo** : `PAL E( SAD LA TO PO LO YI AL YE P*RI( U TLI$ T*$ OD YE AL YE P*RI( POUL SO# E TUD`

## Conclusion

**Corpus suffisant** pour passer à l'étape 4 (split train/valid/test).
