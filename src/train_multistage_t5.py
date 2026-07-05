#!/usr/bin/env python3
"""
train_multistage_t5.py — Expérience A : T5-small multistage (sténo → français).

Étape A1 : préentraînement sur le dataset lexical.
Étape A2 : fine-tuning phrase depuis le meilleur checkpoint lexical.
Sélection du meilleur modèle uniquement sur la validation phrase.
Le test_seq2seq.csv n'est PAS utilisé dans cette étape.

Usage :
    python src/train_multistage_t5.py           # run complet
    python src/train_multistage_t5.py --smoke   # smoke test rapide (50/25 ex.)
"""

import argparse
import sys
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from training_utils import load_seq2seq_csv, TASK_PREFIX
from training_multistage_utils import (
    run_stage, generate_stage_preds, write_stage_reports, update_leaderboard,
)

# ── Configuration ─────────────────────────────────────────────────────────────

RUN_NAME   = "t5_small_multistage_run1"
MODEL_NAME = "google-t5/t5-small"

# Données
LEX_TRAIN = ROOT / "data" / "processed" / "lexical_pretrain_train.csv"
LEX_VALID = ROOT / "data" / "processed" / "lexical_pretrain_valid.csv"
PHR_TRAIN = ROOT / "data" / "splits" / "train_seq2seq.csv"
PHR_VALID = ROOT / "data" / "splits" / "valid_seq2seq.csv"

# Répertoires
MODEL_DIR  = ROOT / "models" / RUN_NAME
REPORTS_DIR = ROOT / "reports" / RUN_NAME

# Sous-ensemble lexical (le corpus complet = 169k, trop lent sur MPS).
# 12 000 train / 2 000 valid = 2× le corpus phrase, suffisant pour apprendre
# les mappings sténo→mot avant le fine-tuning phrase.
MAX_LEX_TRAIN = 12_000
MAX_LEX_VALID =  2_000

# Hyperparamètres A1 — lexical
A1_EPOCHS      = 5
A1_LR          = 1e-4
A1_BATCH       = 8
A1_MAX_SRC_LEN = 128
A1_MAX_TGT_LEN = 128
A1_GEN_LEN     = 128
A1_ES_PAT      = 2

# Hyperparamètres A2 — phrase
A2_EPOCHS      = 8
A2_LR          = 1e-4
A2_BATCH       = 8
A2_MAX_SRC_LEN = 128
A2_MAX_TGT_LEN = 128
A2_GEN_LEN     = 128
A2_ES_PAT      = 2

TASK_PREFIX_STR = TASK_PREFIX


# ── Détection device ──────────────────────────────────────────────────────────


def detect_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── Smoke test ────────────────────────────────────────────────────────────────


def smoke_test() -> None:
    """Vérifie que le pipeline complet tourne sur 50/25 exemples."""
    print("=" * 60)
    print(f"SMOKE TEST — {RUN_NAME}")
    print("=" * 60)
    import evaluate

    device_label = detect_device()
    wer_metric   = evaluate.load("wer")

    lex_train_raw = load_seq2seq_csv(LEX_TRAIN)
    lex_valid_raw = load_seq2seq_csv(LEX_VALID)
    phr_train_raw = load_seq2seq_csv(PHR_TRAIN)
    phr_valid_raw = load_seq2seq_csv(PHR_VALID)

    # Sous-ensemble minimal
    lex_train_raw = {k: v[:50]  for k, v in lex_train_raw.items()}
    lex_valid_raw = {k: v[:25]  for k, v in lex_valid_raw.items()}
    phr_train_raw = {k: v[:50]  for k, v in phr_train_raw.items()}
    phr_valid_raw = {k: v[:25]  for k, v in phr_valid_raw.items()}

    smoke_dir = ROOT / "models" / f"{RUN_NAME}_smoke"

    print("\n[SMOKE A1] Stage lexical…")
    res_a1 = run_stage(
        stage_id="A1-lexical-smoke",
        model_name_or_path=MODEL_NAME,
        train_raw=lex_train_raw,
        valid_raw=lex_valid_raw,
        output_dir=smoke_dir / "stage_a1",
        tokenizer_name=MODEL_NAME,
        num_epochs=1,
        learning_rate=A1_LR,
        batch_size_target=4,
        max_source_length=A1_MAX_SRC_LEN,
        max_target_length=A1_MAX_TGT_LEN,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=A1_GEN_LEN,
        early_stopping_patience=99,
        device_label=device_label,
        wer_metric=wer_metric,
    )

    print("\n[SMOKE A2] Stage phrase…")
    res_a2 = run_stage(
        stage_id="A2-phrase-smoke",
        model_name_or_path=res_a1["best_ckpt"],
        train_raw=phr_train_raw,
        valid_raw=phr_valid_raw,
        output_dir=smoke_dir / "stage_a2",
        tokenizer_name=MODEL_NAME,
        num_epochs=1,
        learning_rate=A2_LR,
        batch_size_target=4,
        max_source_length=A2_MAX_SRC_LEN,
        max_target_length=A2_MAX_TGT_LEN,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=A2_GEN_LEN,
        early_stopping_patience=99,
        device_label=device_label,
        wer_metric=wer_metric,
    )

    # Vérifications
    assert res_a1["best_ckpt"], "best_ckpt A1 vide"
    assert res_a2["best_ckpt"], "best_ckpt A2 vide"
    assert not any(
        not r["source_text"].strip()
        for r in [{"source_text": s} for s in phr_valid_raw["source_text"]]
    ), "source_text vide détecté"
    assert "test" not in str(PHR_TRAIN).lower() or "test_seq" not in str(PHR_TRAIN)

    # Nettoyage smoke
    shutil.rmtree(smoke_dir, ignore_errors=True)
    print("\n[SMOKE] Toutes les vérifications passées.")


# ── Run complet ───────────────────────────────────────────────────────────────


def full_run() -> None:
    print("=" * 60)
    print(f"Expérience A : {RUN_NAME}")
    print("=" * 60)
    import evaluate

    for p in (LEX_TRAIN, LEX_VALID, PHR_TRAIN, PHR_VALID):
        if not p.exists():
            print(f"[ERREUR] Introuvable : {p}")
            sys.exit(1)

    # Vérification explicite que test n'est pas utilisé
    assert "test_seq2seq" not in str(PHR_TRAIN), "PHR_TRAIN pointe vers le test !"
    assert "test_seq2seq" not in str(PHR_VALID), "PHR_VALID pointe vers le test !"

    device_label = detect_device()
    print(f"Device : {device_label}")

    wer_metric = evaluate.load("wer")
    try:
        cer_metric = evaluate.load("cer")
    except Exception:
        cer_metric = None

    print("\n[1] Chargement des données…")
    lex_train_raw = load_seq2seq_csv(LEX_TRAIN)
    lex_valid_raw = load_seq2seq_csv(LEX_VALID)
    phr_train_raw = load_seq2seq_csv(PHR_TRAIN)
    phr_valid_raw = load_seq2seq_csv(PHR_VALID)

    # Sous-échantillonnage lexical reproductible (seed=42)
    import random; rng = random.Random(42)
    def _subsample(raw, n):
        keys = list(raw.keys())
        rows = list(zip(*[raw[k] for k in keys]))
        rng.shuffle(rows)
        rows = rows[:n]
        return {k: [r[i] for r in rows] for i, k in enumerate(keys)}

    lex_train_raw = _subsample(lex_train_raw, MAX_LEX_TRAIN)
    lex_valid_raw = _subsample(lex_valid_raw, MAX_LEX_VALID)

    print(f"  Lexical train : {len(lex_train_raw['source_text']):,} (max {MAX_LEX_TRAIN:,})")
    print(f"  Lexical valid : {len(lex_valid_raw['source_text']):,} (max {MAX_LEX_VALID:,})")
    print(f"  Phrase  train : {len(phr_train_raw['source_text']):,}")
    print(f"  Phrase  valid : {len(phr_valid_raw['source_text']):,}")

    # ── Stage A1 : préentraînement lexical ───────────────────────────────────
    print(f"\n[A1] Préentraînement lexical ({A1_EPOCHS} époques max)…")
    res_a1 = run_stage(
        stage_id="A1-lexical",
        model_name_or_path=MODEL_NAME,
        train_raw=lex_train_raw,
        valid_raw=lex_valid_raw,
        output_dir=MODEL_DIR / "stage_a1",
        tokenizer_name=MODEL_NAME,
        num_epochs=A1_EPOCHS,
        learning_rate=A1_LR,
        batch_size_target=A1_BATCH,
        max_source_length=A1_MAX_SRC_LEN,
        max_target_length=A1_MAX_TGT_LEN,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=A1_GEN_LEN,
        early_stopping_patience=A1_ES_PAT,
        device_label=device_label,
        wer_metric=wer_metric,
    )

    # ── Stage A2 : fine-tuning phrase ────────────────────────────────────────
    print(f"\n[A2] Fine-tuning phrase ({A2_EPOCHS} époques max)…")
    print(f"  Depuis checkpoint : {res_a1['best_ckpt']}")
    res_a2 = run_stage(
        stage_id="A2-phrase",
        model_name_or_path=res_a1["best_ckpt"],
        train_raw=phr_train_raw,
        valid_raw=phr_valid_raw,
        output_dir=MODEL_DIR / "stage_a2",
        tokenizer_name=MODEL_NAME,
        num_epochs=A2_EPOCHS,
        learning_rate=A2_LR,
        batch_size_target=A2_BATCH,
        max_source_length=A2_MAX_SRC_LEN,
        max_target_length=A2_MAX_TGT_LEN,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=A2_GEN_LEN,
        early_stopping_patience=A2_ES_PAT,
        device_label=device_label,
        wer_metric=wer_metric,
    )

    # ── Copier le meilleur checkpoint ────────────────────────────────────────
    best_ckpt_dir = MODEL_DIR / "best_checkpoint"
    print(f"\n[3] Sauvegarde du meilleur checkpoint → {best_ckpt_dir}")
    if best_ckpt_dir.exists():
        shutil.rmtree(best_ckpt_dir)
    shutil.copytree(res_a2["best_ckpt"], best_ckpt_dir)
    res_a2["tokenizer"].save_pretrained(str(MODEL_DIR / "tokenizer"))

    # ── Prédictions sur la validation phrase ─────────────────────────────────
    print("\n[4] Génération des prédictions sur la validation phrase…")
    pred_rows, global_wer, global_cer = generate_stage_preds(
        res_a2["trainer"], res_a2["tokenizer"],
        phr_valid_raw, wer_metric, cer_metric,
    )
    print(f"  WER validation phrase : {global_wer:.4f}")
    print(f"  CER validation phrase : {global_cer:.4f}")

    # ── Rapports ─────────────────────────────────────────────────────────────
    print("\n[5] Écriture des rapports…")
    write_stage_reports(
        run_name=RUN_NAME,
        reports_dir=REPORTS_DIR,
        stage_a1=res_a1,
        stage_a2=res_a2,
        pred_rows=pred_rows,
        global_wer=global_wer,
        global_cer=global_cer,
        valid_raw=phr_valid_raw,
        model_name=MODEL_NAME,
    )

    # ── Mise à jour leaderboard ───────────────────────────────────────────────
    exact_rate = sum(r["exact_match"] for r in pred_rows) / len(pred_rows)
    baseline_entry = {
        "run_name":            "baseline_t5_small_run1",
        "model_name":          "google-t5/t5-small",
        "stage1_lexical":      "non",
        "stage2_phrase":       "oui",
        "replay_lexical":      "non",
        "best_valid_wer":      0.5009,
        "best_valid_cer":      "n/a",
        "exact_match_valid":   "n/a",
        "train_time_seconds":  21056,
        "device_used":         "mps",
        "best_checkpoint_path": str(ROOT / "models" / "t5_small_run1" / "best_checkpoint"),
    }
    exp_a_entry = {
        "run_name":            RUN_NAME,
        "model_name":          MODEL_NAME,
        "stage1_lexical":      "oui",
        "stage2_phrase":       "oui",
        "replay_lexical":      "non",
        "best_valid_wer":      round(global_wer, 4),
        "best_valid_cer":      round(global_cer, 4),
        "exact_match_valid":   round(exact_rate, 4),
        "train_time_seconds":  round(res_a1["duration"] + res_a2["duration"], 1),
        "device_used":         device_label,
        "best_checkpoint_path": str(best_ckpt_dir),
    }

    # On lira le leaderboard existant pour ajouter ByT5 plus tard
    update_leaderboard(ROOT / "reports", [baseline_entry, exp_a_entry])

    # ── Affichage ─────────────────────────────────────────────────────────────
    print("\n  10 prédictions validation :")
    for r in pred_rows[:10]:
        em = "✓" if r["exact_match"] else "✗"
        print(f"  [{em} WER={r['wer_sentence']:.3f}]")
        print(f"    Réf  : {r['target_text'][:70]}")
        print(f"    Préd : {r['prediction_text'][:70]}")
        print()

    print("=" * 60)
    print(f"WER validation phrase : {global_wer:.4f}")
    print(f"CER validation phrase : {global_cer:.4f}")
    print(f"Baseline WER          : 0.5009")
    delta = global_wer - 0.5009
    sign  = "amélioration" if delta < 0 else "dégradation"
    print(f"Delta vs baseline     : {delta:+.4f} ({sign})")
    print(f"Checkpoint            : {best_ckpt_dir}")
    print("=" * 60)


# ── Point d'entrée ────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test rapide sur petit sous-ensemble")
    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    else:
        full_run()


if __name__ == "__main__":
    main()
