#!/usr/bin/env python3
"""
evaluate_on_test.py — Évaluation finale sur le test set.

Charge le meilleur checkpoint, génère les prédictions sur le test set,
calcule WER / CER / exact-match et produit tous les fichiers de rapport.

Usage :
    python src/evaluate_on_test.py
    python src/evaluate_on_test.py --checkpoint_dir models/byt5_small_multistage_run2_final/best_checkpoint
    python src/evaluate_on_test.py --checkpoint_dir <path> --test_file data/splits/test_seq2seq.csv

Aucun réentraînement, aucune modification du checkpoint.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from training_utils import (
    TASK_PREFIX,
    load_seq2seq_csv,
    compute_wer_sentence,
    classify_error_type,
)

# ── Defaults ──────────────────────────────────────────────────────────────────

_DEFAULT_CKPT = ROOT / "models" / "t5_small_run1" / "best_checkpoint"
_DEFAULT_TEST = ROOT / "data" / "splits" / "test_seq2seq.csv"
REPORTS_DIR   = ROOT / "reports"
TASK_PREFIX_STR = TASK_PREFIX

# ── Paramètres de génération (modifiables depuis main selon le modèle) ────────

MAX_SOURCE_LENGTH  = 128
GENERATION_MAX_LEN = 128
EVAL_BATCH_SIZE    = 8


# ── I/O ───────────────────────────────────────────────────────────────────────


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── Génération par batch ───────────────────────────────────────────────────────


def generate_predictions(
    sources: list[str],
    tokenizer,
    model,
    device,
    batch_size: int = EVAL_BATCH_SIZE,
) -> list[str]:
    """
    Génère les prédictions pour toutes les sources, par batches.
    Retourne une liste de chaînes décodées (strip appliqué).
    """
    import torch

    model.eval()
    predictions = []
    n = len(sources)

    for start in range(0, n, batch_size):
        batch_sources = sources[start : start + batch_size]
        inputs_text   = [TASK_PREFIX_STR + s for s in batch_sources]

        enc = tokenizer(
            inputs_text,
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            generated_ids = model.generate(
                **enc,
                max_new_tokens=GENERATION_MAX_LEN,
                num_beams=4,
                early_stopping=True,
            )

        # Clip pour éviter les out-of-range sur MPS
        vocab_size = tokenizer.vocab_size
        generated_ids = generated_ids.clamp(0, vocab_size - 1)

        decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        predictions.extend([d.strip() for d in decoded])

        if (start // batch_size + 1) % 10 == 0 or start + batch_size >= n:
            done = min(start + batch_size, n)
            print(f"    {done:>5} / {n} ({done/n*100:.1f}%)", end="\r", flush=True)

    print()
    return predictions


# ── Métriques ─────────────────────────────────────────────────────────────────


def compute_cer_sentence(prediction: str, reference: str) -> float:
    """
    CER phrase par phrase (Levenshtein sur les caractères).
    Retourne 1.0 si la référence est vide.
    """
    ref_chars  = list(reference.strip())
    pred_chars = list(prediction.strip())

    if not ref_chars:
        return 1.0 if pred_chars else 0.0

    n, m = len(ref_chars), len(pred_chars)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_chars[i - 1] == pred_chars[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[n][m] / n


def build_prediction_rows(
    sources: list[str],
    targets: list[str],
    predictions: list[str],
) -> list[dict]:
    rows = []
    for src, tgt, pred in zip(sources, targets, predictions):
        wer_s = compute_wer_sentence(pred, tgt)
        cer_s = compute_cer_sentence(pred, tgt)
        rows.append({
            "source_text":     src,
            "target_text":     tgt,
            "prediction_text": pred,
            "wer_sentence":    round(wer_s, 4),
            "cer_sentence":    round(cer_s, 4),
            "exact_match":     int(pred.strip() == tgt.strip()),
        })
    return rows


def compute_global_metrics(rows: list[dict], wer_metric, cer_metric) -> dict:
    preds = [r["prediction_text"] for r in rows]
    refs  = [r["target_text"]     for r in rows]

    global_wer = float(wer_metric.compute(predictions=preds, references=refs))

    try:
        global_cer = float(cer_metric.compute(predictions=preds, references=refs))
    except Exception:
        global_cer = float(np.mean([r["cer_sentence"] for r in rows]))

    exact_match_rate = float(np.mean([r["exact_match"] for r in rows]))
    avg_pred_len = float(np.mean([len(r["prediction_text"].split()) for r in rows]))
    avg_ref_len  = float(np.mean([len(r["target_text"].split())     for r in rows]))

    return {
        "global_wer":        round(global_wer, 4),
        "global_cer":        round(global_cer, 4),
        "exact_match_rate":  round(exact_match_rate, 4),
        "avg_pred_length":   round(avg_pred_len, 2),
        "avg_ref_length":    round(avg_ref_len, 2),
    }


# ── Rapports ──────────────────────────────────────────────────────────────────


def write_all_reports(
    rows: list[dict],
    metrics: dict,
    duration: float,
    device_label: str,
    ckpt_dir: Path,
    model_name: str,
    test_csv: Path,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    n = len(rows)

    # ── test_predictions.csv ─────────────────────────────────────────────────
    write_csv(
        REPORTS_DIR / "test_predictions.csv",
        rows,
        ["source_text", "target_text", "prediction_text",
         "wer_sentence", "cer_sentence", "exact_match"],
    )

    # ── test_generation_samples.csv (50 meilleurs WER) ───────────────────────
    sample_rows = sorted(rows, key=lambda r: r["wer_sentence"])[:50]
    write_csv(
        REPORTS_DIR / "test_generation_samples.csv",
        sample_rows,
        ["source_text", "target_text", "prediction_text",
         "wer_sentence", "cer_sentence", "exact_match"],
    )

    # ── test_error_analysis.csv ──────────────────────────────────────────────
    error_rows = []
    for r in rows:
        err_type = classify_error_type(r["prediction_text"], r["target_text"])
        error_rows.append({**r, "error_type_guess": err_type})
    write_csv(
        REPORTS_DIR / "test_error_analysis.csv",
        error_rows,
        ["source_text", "target_text", "prediction_text",
         "wer_sentence", "cer_sentence", "exact_match", "error_type_guess"],
    )

    # ── test_stats.json ──────────────────────────────────────────────────────
    stats = {
        "model_name":               model_name,
        "checkpoint_path":          str(ckpt_dir),
        "test_file":                str(test_csv),
        "test_size":                n,
        "device_used":              device_label,
        "test_wer":                 metrics["global_wer"],
        "test_cer":                 metrics["global_cer"],
        "exact_match_rate":         metrics["exact_match_rate"],
        "avg_prediction_length":    metrics["avg_pred_length"],
        "avg_reference_length":     metrics["avg_ref_length"],
        "evaluation_time_seconds":  round(duration, 1),
        "evaluation_time_human":    _fmt_duration(duration),
    }
    (REPORTS_DIR / "test_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── test_report.md ───────────────────────────────────────────────────────
    _write_test_report(error_rows, metrics, duration, device_label, n,
                       ckpt_dir, test_csv)

    # ── final_metrics_summary.md ─────────────────────────────────────────────
    _write_final_summary(metrics, n, model_name)

    print(f"    test_predictions.csv        → {REPORTS_DIR / 'test_predictions.csv'}")
    print(f"    test_generation_samples.csv → {REPORTS_DIR / 'test_generation_samples.csv'}")
    print(f"    test_error_analysis.csv     → {REPORTS_DIR / 'test_error_analysis.csv'}")
    print(f"    test_stats.json             → {REPORTS_DIR / 'test_stats.json'}")
    print(f"    test_report.md              → {REPORTS_DIR / 'test_report.md'}")
    print(f"    final_metrics_summary.md    → {REPORTS_DIR / 'final_metrics_summary.md'}")


def _fmt_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h{m:02d}m{s:02d}s"


def _write_test_report(
    error_rows: list[dict],
    metrics: dict,
    duration: float,
    device_label: str,
    n: int,
    ckpt_dir: Path,
    test_csv: Path,
) -> None:
    from collections import Counter

    err_counter = Counter(r["error_type_guess"] for r in error_rows)
    err_lines = "\n".join(
        f"| {t} | {c} | {c/n*100:.1f}% |"
        for t, c in err_counter.most_common()
    ) if error_rows else ""

    exact = sum(r["exact_match"] for r in error_rows)

    # Verdict qualitatif
    wer = metrics["global_wer"]
    if wer < 0.20:
        verdict = (
            "**Très bon.** WER < 0.20 : le modèle produit des transcriptions "
            "très proches de la référence. Résultat de qualité production."
        )
    elif wer < 0.30:
        verdict = (
            "**Excellent.** WER entre 0.20 et 0.30 : le modèle produit des transcriptions "
            "très proches de la référence. Déployable en production."
        )
    elif wer < 0.50:
        verdict = (
            "**Correct.** WER entre 0.30 et 0.50 : le modèle capture une part "
            "importante de la structure linguistique. Exploitable comme baseline. "
            "Un modèle plus grand ou un corpus étendu réduirait le WER."
        )
    elif wer < 0.70:
        verdict = (
            "**Partiel.** WER entre 0.50 et 0.70 : environ la moitié des mots "
            "sont correctement prédits. Le modèle apprend la tâche mais le corpus "
            "reste trop petit pour généraliser pleinement."
        )
    else:
        verdict = (
            "**Limité.** WER > 0.70 : le modèle peine à généraliser. "
            "Augmenter significativement le corpus ou passer à un modèle plus grand."
        )

    # 3 bonnes et 3 mauvaises prédictions
    good = [r for r in error_rows if r["exact_match"]][:3]
    bad  = sorted(error_rows, key=lambda r: -r["wer_sentence"])[:3]

    good_lines = "\n".join(
        f"  - **Sténo** : `{r['source_text'][:70]}`\n"
        f"    **Réf**   : {r['target_text']}\n"
        f"    **Préd**  : {r['prediction_text']}"
        for r in good
    ) or "  _(aucune prédiction exacte)_"

    bad_lines = "\n".join(
        f"  - **Sténo** : `{r['source_text'][:70]}`\n"
        f"    **Réf**   : {r['target_text']}\n"
        f"    **Préd**  : {r['prediction_text']} *(WER={r['wer_sentence']})*"
        for r in bad
    ) or "  _(aucune)_"

    # Erreurs fréquentes observées
    most_common_err = err_counter.most_common(1)[0][0] if err_counter else "?"
    err_comment = {
        "mixed_errors":   "Les erreurs sont mixtes (substitutions + insertions/suppressions), "
                          "suggérant que le modèle reconnaît partiellement les patterns "
                          "mais manque de vocabulaire sténo spécialisé.",
        "substitution":   "Les erreurs dominantes sont des substitutions de mots : "
                          "le modèle produit des phrases grammaticalement plausibles "
                          "mais sémantiquement différentes.",
        "hallucination":  "Le modèle hallucine fréquemment des prédictions très courtes "
                          "ou vides, indiquant un problème de longueur à la génération.",
        "truncation":     "Le modèle tronque souvent ses prédictions, "
                          "indiquant que max_new_tokens pourrait être trop court.",
    }.get(most_common_err, f"Type d'erreur dominant : {most_common_err}.")

    md = (
        "# Rapport d'évaluation finale — Test Set\n\n"
        "## 1. Configuration\n\n"
        "| Paramètre | Valeur |\n|---|---|\n"
        f"| Checkpoint | `{ckpt_dir}` |\n"
        f"| Test set | `{test_csv}` |\n"
        f"| Taille du test | {n:,} paires |\n"
        f"| Device | `{device_label}` |\n"
        f"| Durée évaluation | {_fmt_duration(duration)} |\n\n"
        "## 2. Résultats finaux\n\n"
        "| Métrique | Valeur |\n|---|---|\n"
        f"| **WER final** | **{wer:.4f}** |\n"
        f"| CER final | {metrics['global_cer']:.4f} |\n"
        f"| Exact match | {exact:,} / {n:,} ({metrics['exact_match_rate']*100:.2f}%) |\n"
        f"| Longueur moy. prédiction (mots) | {metrics['avg_pred_length']:.2f} |\n"
        f"| Longueur moy. référence (mots) | {metrics['avg_ref_length']:.2f} |\n\n"
        "## 3. Distribution des types d'erreur\n\n"
        "| Type | N | % |\n|---|---|---|\n"
        f"{err_lines}\n\n"
        "## 4. Erreurs fréquentes observées\n\n"
        f"{err_comment}\n\n"
        "## 5. Exemples de bonnes prédictions\n\n"
        f"{good_lines}\n\n"
        "## 6. Exemples d'erreurs typiques\n\n"
        f"{bad_lines}\n\n"
        "## 7. Évaluation qualitative\n\n"
        f"{verdict}\n"
    )
    (REPORTS_DIR / "test_report.md").write_text(md, encoding="utf-8")


def _write_final_summary(metrics: dict, n: int, model_name: str) -> None:
    """Fichier très court, directement réutilisable dans un README."""
    md = (
        "## Résultats finaux du modèle\n\n"
        "| Métrique | Valeur |\n"
        "|---|---|\n"
        f"| Modèle | `{model_name}` |\n"
        "| Train | 6 001 paires |\n"
        "| Validation | 1 000 paires |\n"
        f"| Test | {n:,} paires |\n"
        f"| **WER test** | **{metrics['global_wer']:.4f}** |\n"
        f"| CER test | {metrics['global_cer']:.4f} |\n"
        f"| Exact match | {metrics['exact_match_rate']*100:.2f}% |\n\n"
        "**Usage :**\n"
        "```bash\n"
        "python src/evaluate_on_test.py --checkpoint_dir <path>\n"
        "```\n"
    )
    (REPORTS_DIR / "final_metrics_summary.md").write_text(md, encoding="utf-8")


# ── Affichage ─────────────────────────────────────────────────────────────────


def print_10_predictions(rows: list[dict]) -> None:
    print("\n  10 premières prédictions test :")
    for r in rows[:10]:
        em = "✓" if r["exact_match"] else "✗"
        print(f"  [{em} WER={r['wer_sentence']:.3f} CER={r['cer_sentence']:.3f}]")
        print(f"    Réf  : {r['target_text'][:75]}")
        print(f"    Préd : {r['prediction_text'][:75]}")
        print()


# ── Vérifications ─────────────────────────────────────────────────────────────


def run_assertions(rows: list[dict], metrics: dict) -> None:
    """Vérifie les invariants attendus sur les résultats."""
    n = len(rows)
    assert n > 0, "Aucune prédiction générée"
    empty_preds = [r for r in rows if not r["prediction_text"].strip()]
    assert not empty_preds, f"{len(empty_preds)} prédiction(s) vide(s) détectée(s)"
    for r in rows:
        assert r["source_text"], "source_text vide"
        assert r["target_text"], "target_text vide"
        assert "prediction_text" in r, "colonne prediction_text manquante"
    assert 0.0 <= metrics["global_wer"] <= 5.0, f"WER hors plage : {metrics['global_wer']}"
    print("    [OK] Toutes les vérifications sont passées.")


# ── Détection automatique du modèle ──────────────────────────────────────────


def detect_model_params(ckpt_dir: Path) -> tuple[str, int, int]:
    """
    Lit config.json du checkpoint pour détecter le type de modèle.
    Retourne (model_name, max_source_length, generation_max_len).
    """
    config_path = ckpt_dir / "config.json"
    model_name = "unknown"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        # _name_or_path est souvent présent dans les configs HuggingFace
        model_name = cfg.get("_name_or_path", model_name)

    # ByT5 : encodage byte-level → séquences plus longues
    if "byt5" in model_name.lower() or "byt5" in str(ckpt_dir).lower():
        return model_name, 256, 256

    # T5 standard
    return model_name, 128, 128


# ── Point d'entrée ────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évaluation finale sur le test set."
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=_DEFAULT_CKPT,
        help=f"Répertoire du checkpoint (défaut : {_DEFAULT_CKPT})",
    )
    parser.add_argument(
        "--test_file",
        type=Path,
        default=_DEFAULT_TEST,
        help=f"Fichier CSV de test (défaut : {_DEFAULT_TEST})",
    )
    args = parser.parse_args()

    ckpt_dir = args.checkpoint_dir.resolve() if not args.checkpoint_dir.is_absolute() \
               else args.checkpoint_dir
    test_csv = args.test_file.resolve() if not args.test_file.is_absolute() \
               else args.test_file

    # Résolution des chemins relatifs depuis la racine du projet
    if not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir
    if not test_csv.is_absolute():
        test_csv = ROOT / test_csv

    print("=" * 65)
    print("Évaluation finale sur le test set")
    print("=" * 65)

    # Vérifications préalables
    for p in (ckpt_dir, test_csv):
        if not p.exists():
            print(f"[ERREUR] Introuvable : {p}")
            sys.exit(1)

    # Détection automatique du type de modèle et des longueurs max
    model_name, max_src, gen_max = detect_model_params(ckpt_dir)
    global MAX_SOURCE_LENGTH, GENERATION_MAX_LEN
    MAX_SOURCE_LENGTH  = max_src
    GENERATION_MAX_LEN = gen_max

    print(f"  Checkpoint   : {ckpt_dir}")
    print(f"  Test file    : {test_csv}")
    print(f"  Modèle       : {model_name}")
    print(f"  max_src_len  : {MAX_SOURCE_LENGTH}")
    print(f"  gen_max_len  : {GENERATION_MAX_LEN}")

    # [1] Chargement
    print("\n[1] Chargement du test set…")
    test_raw = load_seq2seq_csv(test_csv)
    sources = test_raw["source_text"]
    targets = test_raw["target_text"]
    print(f"    {len(sources):,} paires chargées")

    # [2] Imports et device
    print("[2] Initialisation du modèle…")
    import torch
    import evaluate as evaluate_lib
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        device_label = "mps"
    else:
        device = torch.device("cpu")
        device_label = "cpu"
    print(f"    Device : {device_label}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), use_safetensors=True)
        model     = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt_dir), use_safetensors=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
        model     = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt_dir))

    model = model.to(device)
    model.eval()
    print(f"    Checkpoint   : {ckpt_dir.name}")
    print(f"    Paramètres   : {sum(p.numel() for p in model.parameters()):,}")

    wer_metric = evaluate_lib.load("wer")
    try:
        cer_metric = evaluate_lib.load("cer")
    except Exception:
        cer_metric = None
        print("    [INFO] Métrique CER non disponible, calcul manuel utilisé.")

    # [3] Génération
    print(f"\n[3] Génération des prédictions ({len(sources):,} exemples)…")
    batch_size = EVAL_BATCH_SIZE
    t0 = time.time()
    predictions = generate_predictions(sources, tokenizer, model, device, batch_size)
    duration = time.time() - t0
    print(f"    Génération terminée en {_fmt_duration(duration)}")

    # [4] Construction des lignes
    print("[4] Calcul des métriques…")
    rows = build_prediction_rows(sources, targets, predictions)
    metrics = compute_global_metrics(rows, wer_metric, cer_metric)

    print(f"    WER global : {metrics['global_wer']:.4f}")
    print(f"    CER global : {metrics['global_cer']:.4f}")
    print(f"    Exact match: {metrics['exact_match_rate']*100:.2f}%")
    print(f"    Longueur moy. prédiction : {metrics['avg_pred_length']:.2f} mots")
    print(f"    Longueur moy. référence  : {metrics['avg_ref_length']:.2f} mots")

    # [5] Vérifications
    print("[5] Vérifications…")
    run_assertions(rows, metrics)

    # [6] Rapports
    print("[6] Écriture des rapports…")
    write_all_reports(rows, metrics, duration, device_label,
                      ckpt_dir, model_name, test_csv)

    # [7] Affichage console
    print_10_predictions(rows)

    print("=" * 65)
    print(f"WER final test  : {metrics['global_wer']:.4f}")
    print(f"CER final test  : {metrics['global_cer']:.4f}")
    print(f"Exact match     : {metrics['exact_match_rate']*100:.2f}%")
    print(f"Durée évaluation: {_fmt_duration(duration)}")
    print(f"Rapports        : {REPORTS_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
