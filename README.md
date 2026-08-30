# Sténographie APS - Conversion français vers sténo

Projet réalisé en Master, dans le cadre de l'UE Application APS.

Ce projet explore la conversion automatique de texte français vers une représentation sténographique. Il combine constitution de corpus, normalisation linguistique, génération de paires d'entraînement, entraînement de modèles T5/ByT5 et évaluation des performances.

## Compétences mises en avant

- Traitement automatique du langage naturel en Python.
- Construction et nettoyage de corpus textuels.
- Entraînement et comparaison de modèles séquence-à-séquence avec Transformers.
- Évaluation expérimentale, rapports de métriques et analyse d'erreurs.
- Structuration d'un pipeline ML reproductible.

## Fonctionnalités

- Parsing d'un lexique sténographique.
- Normalisation et tokenisation de phrases françaises.
- Construction de datasets lexicaux et phrastiques.
- Split train/validation/test avec statistiques.
- Entraînement de modèles T5 et ByT5 multi-étapes.
- Évaluation sur jeu de test et génération de rapports.

## Technologies

Python, Hugging Face Transformers, T5, ByT5, pandas, scikit-learn, PyTorch, NLP, entraînement supervisé.

## Structure

- `src/` : scripts de préparation de données, entraînement et évaluation.
- `reports/` : rapports et métriques d'expérience conservés pour documenter le travail.
- `requirements.txt` : dépendances Python.

## Données et modèles

Le dossier original contenait des datasets, checkpoints et modèles entraînés très volumineux. Ils ne sont pas inclus dans cette version publique afin de garder un dépôt exploitable sur GitHub.

Les dossiers suivants sont volontairement exclus :

- `data/`
- `models/`
- checkpoints d'entraînement
- fichiers `*.pt` et `*.safetensors`

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Notes

Ce dépôt présente le pipeline, les scripts et les résultats principaux. Pour reproduire entièrement l'entraînement, il faut reconstruire les données à partir des sources utilisées pendant le projet.
## Comparaison avec une seconde approche

Ce dépôt présente le projet Sténo comme une démarche complète de traitement
automatique du langage naturel (NLP) : construction de corpus, normalisation,
entraînement ByT5 et évaluation contrôlée.

Une seconde approche, développée dans le cadre du même sujet d'Application APS
et corrigée/enrichie au cours du travail partagé avec Walid Farah, est étudiée
comme baseline comparative. Il s'agit de deux solutions parallèles, et non de
deux étapes successives du même modèle.

| Élément | Pipeline Sténo | Baseline comparative |
|---|---:|---:|
| Modèle | ByT5-small multistage | ByT5-small direct |
| Paires phrases d'entraînement | 6 001 | 18 000 |
| Paires de test | 5 000 | 5 000 |
| WER rapporté | **12,49 %** | **7,27 %** |
| Longueur moyenne du test | 11,70 mots | 8,93 mots |
| Doublons train/test | 0 | 205 paires |

La baseline obtient le meilleur score brut, mais les résultats ne sont pas
parfaitement comparables : les jeux de test sont différents, les phrases de
la baseline sont plus courtes et son test contient des chevauchements avec
l'entraînement. Le pipeline Sténo utilise un split dédoublonné et vérifie
l'absence de chevauchement entre train, validation et test.

Cette comparaison illustre une idée importante en IA : un WER plus faible ne
suffit pas à prouver qu'un modèle généralise mieux. Le protocole expérimental,
la prévention des fuites de données et la reproductibilité comptent également.

Le détail des métriques, des différences de données et des limites figure dans
[`reports/comparison_steno_walid.md`](reports/comparison_steno_walid.md).