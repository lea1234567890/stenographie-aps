# Comparaison Étape 3 vs Étape 3b

## Résultat global

| Indicateur | Étape 3 | Étape 3b | Gain |
|---|---|---|---|
| Paires converties | 297 | 719 | **+422 (142.1%)** |
| Tokens non résolus | 1721 | 1,299 | — |

## Mots récupérés grâce au supplément strict

| Mot | Sténo inféré | Preuves |
|---|---|---|
| `les` | `LE` | 15 |
| `le` | `L` | 13 |
| `temps` | `TA#` | 8 |
| `prix` | `PRI` | 6 |
| `d'eau` | `T*O` | 5 |
| `dans` | `T*A#` | 4 |
| `jour` | `YOUL` | 4 |
| `d'or` | `T*OL` | 3 |

## Exemples de phrases débloquées par le supplément

  - **FR** : il a également été le premier à identifier le phénomène de la grammaticalisation
    **Sténo** : `IL A E K*ALD( E TE L PR MYE A I T*A# TFYE L FE NO ME# T* LA K*RA MA TI KA LI S*A(`
  - **FR** : ils sont aussi présents dans de nombreux domaines distincts
    **Sténo** : `IL$ SO# O SI PRE S*A# T*A# T* NO# P*REU T*O ME# T*I$ TI#`
  - **FR** : les nombres complexes sont aussi très utilisés ainsi que les rationnels
    **Sténo** : `LE NO# PR KO# PLE$( SO# O SI TRE U TLI S*E I# SI K LE RA SYO NEL`
  - **FR** : les propriétés géométriques de la structure permettent la démonstration de nombreux théorèmes
    **Sténo** : `LE PRO PRYED YE O ME TRI( T* LA SRU( TUL PEL MED LA T*E MO# STRA( T* NO# P*REU TE O RE#(`
  - **FR** : une méthode beaucoup plus puissante est nécessaire dans le cas général
    **Sténo** : `U#( ME TOD P*O KOU PLU$ PUI SA#D E NE SE SEL T*A# L KA YE NE RAL`
  - **FR** : les définitions officielles de certaines structures algébriques ont émergé au
    **Sténo** : `LE T*E FNI( O FI SYEL T* SEL TE# TRU( TUL AL YE P*RI( O# E MEL YE O`
  - **FR** : c'est archimède qui proposa le premier un algorithme pour le calcul de
    **Sténo** : `S*EA AL SKI MED KI PRO PO S*A L PR MYE U# AL K*O RID POUL L KAL KUL T*`
  - **FR** : le terme est également employé comme adjectif
    **Sténo** : `L TEL#( E E K*ALD( A# PLOI YE KO#( AD YE( TI$`
  - **FR** : la seconde quantité estimée est la quantité de mémoire nécessaire pour effectuer les calculs
    **Sténo** : `LA SKO#D KA# TID E$ TI ME E LA KA# TID T* ME MOIL NE SE SEL POUL E FE( TU E LE KAL KUL`
  - **FR** : le pouvoir judiciaire est indépendant des deux premiers
    **Sténo** : `L POU F*IL YU T*I SYEL E I# T*E PA# T*A# T*$ T*EU PR MYE`

## Analyse

Le supplément strict a permis de récupérer **422 paires supplémentaires**
(+142.1%) en ajoutant 8 mots au lexique.

Les mots les plus impactants : `les`, `le`, `temps`, `prix`, `d'eau`.

Le corpus v2 est maintenant **suffisant** pour passer à l'étape 4.
