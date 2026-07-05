# Rapport de couverture lexicale v2 — Wikipedia FR

## Vue d'ensemble (v2)

| Métrique | Valeur |
|---|---|
| Articles parcourus | 38 |
| Phrases extraites (brut) | 9,231 |
| Phrases retenues (après filtres) | 5,000 |
| Total tokens | 77,822 |
| Tokens connus (%) | 89.28 % |
| Tokens inconnus (%) | 10.72 % |
| Tokens uniques connus | 9,669 |
| Tokens uniques inconnus | 4,291 |

## Distribution de couverture par phrase (v2)

| Seuil | Phrases | % du total |
|---|---|---|
| Couverture = 100 % | 1,096 | 21.9 % |
| Couverture ≥ 95 % | 1,420 | 28.4 % |
| Couverture ≥ 90 % | 2,655 | 53.1 % |
| Couverture ≥ 80 % | 4,331 | 86.6 % |
| Couverture ≥ 70 % | 4,808 | 96.2 % |

## Comparaison v1 → v2

| Métrique | v1 | v2 | Δ |
|---|---|---|---|
| Phrases retenues | 5,000 | 5,000 | +0 |
| Total tokens | 77,670 | 77,822 | +152 |
| Tokens connus (%) | 80.67 % | 89.28 % | +8.61 % |
| Tokens inconnus (%) | 19.33 % | 10.72 % | -8.61 % |
| Tokens uniques connus | 9,312 | 9,669 | +357 |
| Tokens uniques inconnus | 4,504 | 4,291 | -213 |
| Phrases couv. = 100 % | 339 | 1,096 | +757 |
| Phrases couv. ≥ 95 % | 432 | 1,420 | +988 |
| Phrases couv. ≥ 90 % | 1,092 | 2,655 | +1,563 |
| Phrases couv. ≥ 80 % | 2,933 | 4,331 | +1,398 |
| Phrases couv. ≥ 70 % | 4,169 | 4,808 | +639 |

## Analyse des causes de faux inconnus (v1 → v2)

### Bug 1 — Clé de lookup non-tokenisée (principal)

En v1, le set de référence était construit à partir des `fr_key` brutes :
une entrée multi-mots comme `quelque chose` ou `d'entre` était ajoutée
telle quelle, sans tokenisation. Lors de la comparaison token par token
sur Wikipedia, `quelque`, `chose`, `d`, `entre` n'étaient pas trouvés.

**Correction v2** : chaque `fr_key` est tokenisée avant d'être ajoutée
au set de référence. Résultat : `le`, `les`, `dans`, `sa`, `entre`, `être`…
sont désormais connus (issus d'entrées multi-mots du lexique).

### Bug 2 — Apostrophe typographique vs droite

Wikipedia utilise `'` (U+2019, apostrophe typographique) ; le lexique
utilise `'` (U+0027, apostrophe droite ASCII). En v1, `d'entre`, `n'est`,
`qu'il`… étaient systématiquement marqués inconnus malgré leur présence
dans le lexique.

**Correction v2** : normalisation U+2019 → U+0027 appliquée avant toute
tokenisation et comparaison.

### Bug 3 — Tokeniseur : `re.IGNORECASE` non fiable pour les accents

En v1, le tokeniseur utilisait `re.IGNORECASE` avec une classe de lettres
minuscules. Pour certains caractères non-ASCII (ç, œ…), Python peut ne pas
appliquer la correspondance insensible à la casse, causant des découpages
comme `François` → `fran` + `ois`.

**Correction v2** : classe de lettres explicite incluant majuscules et
minuscules (`[a-zA-ZàâäçéèêëîïôùûüÿæœÀÂÄÇÉÈÊËÎÏÔÙÛÜŸÆŒ]`), sans
`re.IGNORECASE`.

### Filtres renforcés

En v1, des phrases avec tableaux wikitext (`|`), listes (`--`), noms
techniques (`_`), suites de noms propres… passaient les filtres et
dégradaient la couverture avec du bruit lexical.

**Correction v2** : rejet explicite des signaux de bruit, seuil chiffres
abaissé à 15 %, rejet des phrases avec ratio de majuscules internes > 50 %.

## Diagnostic des tokens inconnus restants (v2)

| Type | Nombre de tokens dans le top 200 |
|---|---|
| truly_oov | 199 |
| filter_noise | 1 |

## Top 200 mots inconnus les plus fréquents (v2)

| Rang | Token | Occurrences |
|---|---|---|
| 1 | lui | 72 |
| 2 | l'arménie | 63 |
| 3 | l'auvergne | 56 |
| 4 | l'aude | 48 |
| 5 | l'arabie | 45 |
| 6 | l'allier | 43 |
| 7 | l'argentine | 38 |
| 8 | l'afghanistan | 37 |
| 9 | l'empire | 31 |
| 10 | amd | 31 |
| 11 | talibans | 30 |
| 12 | leblanc | 29 |
| 13 | l'année | 28 |
| 14 | l'afrique | 28 |
| 15 | l'ensemble | 27 |
| 16 | l'ouest | 27 |
| 17 | l'autriche | 26 |
| 18 | l'aïkido | 25 |
| 19 | l'arc | 24 |
| 20 | japon | 24 |
| 21 | écrit | 23 |
| 22 | d'apple | 23 |
| 23 | différentes | 22 |
| 24 | critiques | 22 |
| 25 | l'histoire | 21 |
| 26 | n'a | 21 |
| 27 | l'andorre | 21 |
| 28 | font | 19 |
| 29 | dix | 19 |
| 30 | d'arsène | 19 |
| 31 | d'euros | 18 |
| 32 | l'ancienne | 18 |
| 33 | l'aveyron | 18 |
| 34 | l'ardèche | 18 |
| 35 | l'iphone | 18 |
| 36 | vectoriel | 17 |
| 37 | réalisé | 17 |
| 38 | l'entreprise | 17 |
| 39 | l'ariège | 17 |
| 40 | l'aube | 17 |
| 41 | l'astronomie | 17 |
| 42 | celles | 16 |
| 43 | d'ailleurs | 16 |
| 44 | l'autre | 16 |
| 45 | l'industrie | 16 |
| 46 | suivant | 15 |
| 47 | d'europe | 15 |
| 48 | l'apple | 15 |
| 49 | œuvre | 14 |
| 50 | l'organisation | 14 |
| 51 | d'origine | 14 |
| 52 | l'influence | 14 |
| 53 | l'aisne | 14 |
| 54 | saoud | 14 |
| 55 | watch | 14 |
| 56 | l'armée | 13 |
| 57 | n'ont | 13 |
| 58 | mohammad | 13 |
| 59 | d'afghanistan | 13 |
| 60 | l'origine | 13 |
| 61 | l'angola | 13 |
| 62 | l'ordre | 12 |
| 63 | l'objectif | 12 |
| 64 | retour | 12 |
| 65 | l'iran | 12 |
| 66 | nommé | 12 |
| 67 | l'économie | 12 |
| 68 | l'agriculture | 12 |
| 69 | l'arrivée | 12 |
| 70 | ada | 12 |
| 71 | d'aurillac | 12 |
| 72 | d'armes | 12 |
| 73 | l'insee | 12 |
| 74 | d'afrique | 12 |
| 75 | d'arménie | 12 |
| 76 | ios | 12 |
| 77 | qu'un | 11 |
| 78 | s'étend | 11 |
| 79 | soutien | 11 |
| 80 | khan | 11 |
| 81 | majeure | 11 |
| 82 | tableau | 11 |
| 83 | l'algèbre | 10 |
| 84 | l'algorithme | 10 |
| 85 | l'élection | 10 |
| 86 | œuvres | 10 |
| 87 | restent | 10 |
| 88 | octobre | 10 |
| 89 | l'indépendance | 10 |
| 90 | l'usine | 10 |
| 91 | attribuent | 10 |
| 92 | pamiers | 10 |
| 93 | ueshiba | 10 |
| 94 | tori | 10 |
| 95 | montre | 9 |
| 96 | simple | 9 |
| 97 | s'élève | 9 |
| 98 | l'assemblée | 9 |
| 99 | l'association | 9 |
| 100 | d'environ | 9 |
| 101 | l'âge | 9 |
| 102 | jeune | 9 |
| 103 | violence | 9 |
| 104 | l'université | 9 |
| 105 | l'alliance | 9 |
| 106 | l'anglais | 9 |
| 107 | brioude | 9 |
| 108 | d'altitude | 9 |
| 109 | l'élevage | 9 |
| 110 | l'occitan | 9 |
| 111 | saint-sépulcre | 9 |
| 112 | l'espagne | 9 |
| 113 | mifune | 9 |
| 114 | l'anc | 9 |
| 115 | l'application | 9 |
| 116 | abdelaziz | 9 |
| 117 | ibn | 9 |
| 118 | d'andorre | 9 |
| 119 | l'académie | 8 |
| 120 | l'étude | 8 |
| 121 | republican | 8 |
| 122 | army | 8 |
| 123 | travailler | 8 |
| 124 | huit | 8 |
| 125 | reprises | 8 |
| 126 | s'y | 8 |
| 127 | représentait | 8 |
| 128 | l'an | 8 |
| 129 | arvernes | 8 |
| 130 | l'activité | 8 |
| 131 | l'équipe | 8 |
| 132 | d'habitants | 8 |
| 133 | l'altitude | 8 |
| 134 | l'enseignement | 8 |
| 135 | occitanie | 8 |
| 136 | couserans | 8 |
| 137 | ariégeois | 8 |
| 138 | limoux | 8 |
| 139 | akira | 8 |
| 140 | l'ipod | 8 |
| 141 | l'ipad | 8 |
| 142 | l'emploi | 7 |
| 143 | vectoriels | 7 |
| 144 | consiste | 7 |
| 145 | d'amérique | 7 |
| 146 | suprême | 7 |
| 147 | l'empereur | 7 |
| 148 | l'utilisation | 7 |
| 149 | l'opposition | 7 |
| 150 | l'indice | 7 |
| 151 | l'axe | 7 |
| 152 | l'œuvre | 7 |
| 153 | l'identité | 7 |
| 154 | certaine | 7 |
| 155 | l'église | 7 |
| 156 | l'islam | 7 |
| 157 | durrani | 7 |
| 158 | l'éducation | 7 |
| 159 | d'exploitation | 7 |
| 160 | l'exploitation | 7 |
| 161 | estime | 7 |
| 162 | auvergne-rhône-alpes | 7 |
| 163 | reconnue | 7 |
| 164 | préfecture | 7 |
| 165 | bourbonnaise | 7 |
| 166 | liturgiques | 7 |
| 167 | plata | 7 |
| 168 | tv | 7 |
| 169 | réalisateurs | 7 |
| 170 | yamamoto | 7 |
| 171 | kagemusha | 7 |
| 172 | l'apartheid | 7 |
| 173 | morihei | 7 |
| 174 | l'adversaire | 7 |
| 175 | ceinture | 7 |
| 176 | mpla | 7 |
| 177 | d'amd | 7 |
| 178 | athlon | 7 |
| 179 | keynote | 7 |
| 180 | d'iphone | 7 |
| 181 | mini | 7 |
| 182 | l'espace | 6 |
| 183 | l'élément | 6 |
| 184 | irish | 6 |
| 185 | possèdent | 6 |
| 186 | l'innovation | 6 |
| 187 | l'étranger | 6 |
| 188 | cœur | 6 |
| 189 | l'écrivain | 6 |
| 190 | l'article | 6 |
| 191 | d'asie | 6 |
| 192 | l'unesco | 6 |
| 193 | l'ancien | 6 |
| 194 | retourne | 6 |
| 195 | limagnes | 6 |
| 196 | l'aire | 6 |
| 197 | l'abbaye | 6 |
| 198 | cabrette | 6 |
| 199 | puissant | 6 |
| 200 | cinquante | 6 |

## Commentaire sur la qualité des phrases retenues

Les filtres v2 renforcés (rejet `|`, `--`, `_`, majuscules internes,
saut de ligne interne) permettent d'écarter les lignes de tableau,
bibliographies, listes et suites de noms propres qui dégradaient
la mesure en v1. Les phrases retenues sont plus représentatives du
français courant, ce qui fiabilise la mesure de couverture avant
la construction du corpus sténo → français (étape 3).
