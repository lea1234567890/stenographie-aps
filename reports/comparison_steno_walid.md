# Comparaison des deux approches Sténo

## Objectif

Les deux projets réalisent la même tâche générale : convertir une séquence
sténographique française en texte français à l'aide d'un modèle seq2seq.
Cette comparaison sert à distinguer la performance mesurée de la qualité du
protocole expérimental.

Les approches sont comparées comme deux solutions parallèles, et non comme
deux phases successives d'un seul modèle.

## Résultats disponibles

| Critère | Pipeline Sténo | Baseline comparative |
|---|---:|---:|
| Modèle | `google/byt5-small` multistage | `google/byt5-small` direct |
| Paires phrases d'entraînement | 6 001 | 18 000 |
| Paires de validation | 1 000 | 2 000 |
| Paires de test | 5 000 | 5 000 |
| WER test | **12,49 %** | **7,27 %** |
| CER test | **3,76 %** | Non enregistré |
| Correspondance exacte | **36,40 %** | Non enregistrée |
| Longueur moyenne des cibles test | 11,70 mots | 8,93 mots |
| Doublons train/test | 0 | 205 paires |

Le WER mesure des erreurs au niveau des mots. Ainsi, 7,27 % signifie environ
7,27 erreurs de mots pour 100 mots de référence ; cela ne signifie pas que
7,27 % des phrases sont entièrement fausses.

## Pourquoi la baseline obtient-elle un meilleur score ?

Le résultat brut favorise la baseline pour plusieurs raisons plausibles :

1. Elle est entraînée sur 18 000 phrases, contre 6 001 phrases de niveau
   phrase pour le pipeline Sténo. Le pipeline Sténo ajoute un pré-entraînement
   lexical, mais celui-ci ne remplace pas entièrement des exemples de phrases.
2. Son test contient des phrases plus courtes en moyenne, ce qui rend la
   prédiction moins difficile.
3. Le test de la baseline contient des répétitions et des chevauchements avec
   l'entraînement : 205 paires train/test identiques et 49 paires
   validation/test identiques ont été détectées dans les fichiers locaux.
4. Le code de la baseline construit son dictionnaire à partir de
   `trainvalid.steno.txt` et `test.steno.txt`, alors que le pipeline Sténo
   construit son lexique canonique à partir de `train_valid.steno.txt`.
   Cela peut donner à la baseline des informations supplémentaires lors de
   la génération des exemples.

Ces éléments ne prouvent pas que la baseline est mauvaise. Ils montrent que
son score de 7,27 % est probablement plus optimiste et qu'il ne permet pas,
à lui seul, de conclure que son modèle généralise mieux.

## Ce que le pipeline Sténo apporte

Le pipeline Sténo privilégie un protocole plus contrôlé :

- lexique canonique et normalisation linguistique explicites ;
- filtrage des phrases et contrôle de couverture lexicale ;
- suppression des doublons ;
- séparation train/validation/test avec zéro chevauchement détecté ;
- split stratifié selon la longueur des phrases ;
- comparaison de plusieurs entraînements T5/ByT5 ;
- évaluation finale avec WER, CER, correspondance exacte et analyse d'erreurs.

Il est donc particulièrement intéressant pour montrer une démarche complète
de recherche et d'ingénierie NLP, même si son meilleur WER affiché est
supérieur.

## Comparaison équitable à réaliser éventuellement

Pour comparer réellement les modèles, il faudrait :

1. utiliser exactement le même jeu de test dédoublonné ;
2. construire les dictionnaires uniquement avec les données d'entraînement ;
3. appliquer la même normalisation des textes ;
4. utiliser la même longueur maximale et les mêmes paramètres de génération ;
5. publier WER, CER et correspondance exacte pour les deux modèles.

## Attribution

La baseline correspond au dossier local `Projet_walid/Projet_APS`. Son code a
été modifié et amélioré au cours du travail partagé avec Walid Farah. Cette
mention est conservée pour distinguer clairement les deux approches et
documenter leur origine.
