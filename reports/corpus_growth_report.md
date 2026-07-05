# Rapport de croissance du corpus — Étape 3c

## 1. Vue d'ensemble

| Indicateur | Valeur |
|---|---|
| Articles Wikipedia parcourus | 945 |
| Phrases extraites (split) | 155,885 |
| Phrases préfiltrées (cov ≥ 0.9, 5-20 tokens) | 33,047 |
| Conversions réussies | 12,001 |
| Paires finales (dédupliquées) | **12,001** |
| Objectif | 12,000 |

## 2. Raisons de rejet

| Raison | Nombre |
|---|---|
| Couverture < 0.9 | 28,787 |
| Longueur hors plage (5-20) | 94,051 |
| Token(s) non résolu(s) | 20,886 |

## 3. Qualité des paires

| Indicateur | Valeur |
|---|---|
| Longueur moyenne FR (tokens) | 11.70 |
| Longueur moyenne sténo (unités) | 11.22 |

## 4. Croissance du corpus (checkpoints)

| Articles | Converties (brut) | Paires (dédup) |
|---|---|---|
| 100 | 1,356 | 1,356 |
| 200 | 2,345 | 2,345 |
| 300 | 3,849 | 3,849 |
| 400 | 4,911 | 4,911 |
| 500 | 6,092 | 6,092 |
| 600 | 7,051 | 7,051 |
| 700 | 8,813 | 8,813 |
| 800 | 10,193 | 10,193 |
| 900 | 11,639 | 11,639 |
| 945 | 12,001 | 12,001 |

## 5. Top 10 articles les plus productifs

| Article | Phrases vues | Paires converties |
|---|---|---|
| Grèce | 1,206 | 161 |
| Cuisine des États-Unis | 1,254 | 158 |
| Grenoble | 1,401 | 130 |
| Chili | 945 | 129 |
| Brésil | 1,094 | 119 |
| Auvergne | 990 | 106 |
| Floride | 792 | 100 |
| Festival de Cannes | 822 | 98 |
| Coupe du monde de football | 882 | 98 |
| Château de Fontainebleau | 945 | 94 |

## 6. Exemples de paires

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

## 7. Conclusion

**Objectif atteint** : 12,001 paires ≥ 12,000. Prêt pour l'étape 4 (split train/valid/test).
