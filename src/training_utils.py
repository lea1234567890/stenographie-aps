"""
training_utils.py — Utilitaires pour l'entraînement T5 (étape 5).

Fournit :
  - load_seq2seq_csv()        : lecture des fichiers train/valid
  - preprocess_function()     : tokenisation pour T5 seq2seq
  - compute_wer_sentence()    : WER phrase par phrase
  - classify_error_type()     : catégorie d'erreur (pour valid_error_analysis)
"""

import csv
import re
from pathlib import Path

import numpy as np


# ── Chargement des données ────────────────────────────────────────────────────


def load_seq2seq_csv(path: Path) -> dict[str, list[str]]:
    """
    Lit un fichier CSV avec colonnes source_text / target_text.
    Retourne un dict {"source_text": [...], "target_text": [...]}.
    Rejette les lignes vides sur l'une ou l'autre colonne.
    """
    sources, targets = [], []
    n_skipped = 0
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            src = row.get("source_text", "").strip()
            tgt = row.get("target_text", "").strip()
            if src and tgt:
                sources.append(src)
                targets.append(tgt)
            else:
                n_skipped += 1
    if n_skipped:
        print(f"  [AVERTISSEMENT] {n_skipped} lignes vides ignorées dans {path.name}")
    return {"source_text": sources, "target_text": targets}


# ── Tokenisation ──────────────────────────────────────────────────────────────

TASK_PREFIX = "transcribe steno to french: "


def preprocess_function(
    examples: dict,
    tokenizer,
    max_source_length: int = 128,
    max_target_length: int = 128,
    prefix: str = TASK_PREFIX,
) -> dict:
    """
    Tokenise les paires source / target pour T5.
    Les sources reçoivent le préfixe de tâche.
    Les labels -100 indiquent les tokens de padding (ignorés par la loss).
    """
    inputs = [prefix + src for src in examples["source_text"]]

    model_inputs = tokenizer(
        inputs,
        max_length=max_source_length,
        truncation=True,
        padding=False,
    )

    labels = tokenizer(
        text_target=examples["target_text"],
        max_length=max_target_length,
        truncation=True,
        padding=False,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


# ── WER phrase par phrase ────────────────────────────────────────────────────


def compute_wer_sentence(prediction: str, reference: str) -> float:
    """
    Calcule le WER pour une phrase individuelle.
    WER = (S + D + I) / N  où N = nombre de mots de référence.
    Retourne 1.0 si la référence est vide.
    """
    ref_words  = reference.strip().split()
    pred_words = prediction.strip().split()

    if not ref_words:
        return 1.0 if pred_words else 0.0

    n = len(ref_words)
    m = len(pred_words)

    # Distance de Levenshtein sur les mots
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == pred_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[n][m] / n


# ── Classification des erreurs ────────────────────────────────────────────────


def classify_error_type(prediction: str, reference: str) -> str:
    """
    Propose une catégorie d'erreur en comparant prédiction et référence.

    Catégories :
      exact_match       — prédiction == référence (mot pour mot)
      hallucination     — prédiction très courte ou vide face à une référence longue
      truncation        — prédiction tronquée (commence bien mais finit trop tôt)
      substitution      — mots différents, longueurs proches
      mixed_errors      — combinaison d'insertions, suppressions, substitutions
    """
    pred = prediction.strip()
    ref  = reference.strip()

    if pred == ref:
        return "exact_match"

    pred_words = pred.split()
    ref_words  = ref.split()

    n_ref  = len(ref_words)
    n_pred = len(pred_words)

    if n_pred == 0 or (n_ref > 0 and n_pred / n_ref < 0.3):
        return "hallucination"

    # Vérifier si la prédiction est un préfixe de la référence
    if n_pred < n_ref and ref_words[:n_pred] == pred_words:
        return "truncation"

    # Ratio longueur
    length_ratio = n_pred / n_ref if n_ref else 1.0

    # Compter les mots en commun
    common = len(set(pred_words) & set(ref_words))
    overlap = common / n_ref if n_ref else 0

    if 0.8 <= length_ratio <= 1.2 and overlap < 0.5:
        return "substitution"

    return "mixed_errors"
