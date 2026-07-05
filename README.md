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
