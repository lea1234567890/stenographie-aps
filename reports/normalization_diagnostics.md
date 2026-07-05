# Diagnostic de normalisation — Tokens inconnus v2

Ce fichier détaille les 200 tokens inconnus les plus fréquents après
application du pipeline v2 (apostrophes normalisées, tokeniseur corrigé,
lexique tokenisé).

## Répartition par type de problème

| Type | Définition | Tokens |
|---|---|---|
| `truly_oov`           | Absent du lexique train_valid | — |
| `apostrophe_mismatch` | Présent après normalisation apo (résiduel v1) | — |
| `filter_noise`        | Contient des chiffres ou est très court | — |
| `unclear`             | Présent dans fr_key brut mais pas trouvé | — |

## Type : `filter_noise` (1 tokens)

| Token | Occ. | Exact | Apo norm. | Casefold |
|---|---|---|---|---|
| tv | 7 | ✗ | ✗ | ✗ |

## Type : `truly_oov` (199 tokens)

| Token | Occ. | Exact | Apo norm. | Casefold |
|---|---|---|---|---|
| lui | 72 | ✗ | ✗ | ✗ |
| l'arménie | 63 | ✗ | ✗ | ✗ |
| l'auvergne | 56 | ✗ | ✗ | ✗ |
| l'aude | 48 | ✗ | ✗ | ✗ |
| l'arabie | 45 | ✗ | ✗ | ✗ |
| l'allier | 43 | ✗ | ✗ | ✗ |
| l'argentine | 38 | ✗ | ✗ | ✗ |
| l'afghanistan | 37 | ✗ | ✗ | ✗ |
| l'empire | 31 | ✗ | ✗ | ✗ |
| amd | 31 | ✗ | ✗ | ✗ |
| talibans | 30 | ✗ | ✗ | ✗ |
| leblanc | 29 | ✗ | ✗ | ✗ |
| l'année | 28 | ✗ | ✗ | ✗ |
| l'afrique | 28 | ✗ | ✗ | ✗ |
| l'ensemble | 27 | ✗ | ✗ | ✗ |
| l'ouest | 27 | ✗ | ✗ | ✗ |
| l'autriche | 26 | ✗ | ✗ | ✗ |
| l'aïkido | 25 | ✗ | ✗ | ✗ |
| l'arc | 24 | ✗ | ✗ | ✗ |
| japon | 24 | ✗ | ✗ | ✗ |
| écrit | 23 | ✗ | ✗ | ✗ |
| d'apple | 23 | ✗ | ✗ | ✗ |
| différentes | 22 | ✗ | ✗ | ✗ |
| critiques | 22 | ✗ | ✗ | ✗ |
| l'histoire | 21 | ✗ | ✗ | ✗ |
| n'a | 21 | ✗ | ✗ | ✗ |
| l'andorre | 21 | ✗ | ✗ | ✗ |
| font | 19 | ✗ | ✗ | ✗ |
| dix | 19 | ✗ | ✗ | ✗ |
| d'arsène | 19 | ✗ | ✗ | ✗ |
| *(+169 autres…)* | | | | |
