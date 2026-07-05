#!/usr/bin/env python3
"""
train_multistage_byt5.py — Expérience B : ByT5-small multistage (sténo → français).

ByT5 est un modèle byte-level (pas de sous-mots) : il opère directement sur
les octets UTF-8. Avantages pour notre tâche :
  - Aucun OOV : chaque caractère sténo est encodé en bytes.
  - Robuste aux symboles rares (#, *, $, (, ), etc.) du lexique sténo.
Inconvénient : les séquences sont plus longues en bytes → max_length plus grand.

Choix du préfixe :
  Même préfixe que T5 : "transcribe steno to french: "
  ByT5 supporte les préfixes textuels (c'est une variante T5).
  Le coût en bytes est fixe (30 octets), négligeable par rapport à la longueur
  maximale de 256 bytes utilisée ici.

Longueurs choisies :
  - max_source_length = 256  (p95 phrase = 143 bytes, max = 188)
  - max_target_length = 256  (p95 phrase = 122 bytes, max = 160)

Étape B1 : préentraînement sur le dataset lexical.
Étape B2 : fine-tuning phrase depuis le meilleur checkpoint lexical.
Le test_seq2seq.csv n'est PAS utilisé dans cette étape.

Usage :
    python src/train_multistage_byt5.py           # run complet
    python src/train_multistage_byt5.py --smoke   # smoke test rapide
"""

import argparse
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from training_utils import load_seq2seq_csv, TASK_PREFIX
from training_multistage_utils import (
    run_stage, generate_stage_preds, write_stage_reports, update_leaderboard,
)

# ── Configuration ─────────────────────────────────────────────────────────────

RUN_NAME   = "byt5_small_multistage_run1"
MODEL_NAME = "google/byt5-small"

# ByT5 : séquences byte-level → longueurs plus grandes
BYT5_MAX_SRC = 256
BYT5_MAX_TGT = 256

# Sous-ensemble lexical (12 000 / 2 000 = 2× le corpus phrase)
MAX_LEX_TRAIN = 12_000
MAX_LEX_VALID =  2_000

# Données (identiques à l'expérience A)
LEX_TRAIN = ROOT / "data" / "processed" / "lexical_pretrain_train.csv"
LEX_VALID = ROOT / "data" / "processed" / "lexical_pretrain_valid.csv"
PHR_TRAIN = ROOT / "data" / "splits" / "train_seq2seq.csv"
PHR_VALID = ROOT / "data" / "splits" / "valid_seq2seq.csv"

# Répertoires
MODEL_DIR   = ROOT / "models" / RUN_NAME
REPORTS_DIR = ROOT / "reports" / RUN_NAME

# Hyperparamètres B1 — lexical
B1_EPOCHS  = 5
B1_LR      = 1e-4
B1_BATCH   = 8
B1_GEN_LEN = 256
B1_ES_PAT  = 2

# Hyperparamètres B2 — phrase
B2_EPOCHS  = 8
B2_LR      = 1e-4
B2_BATCH   = 8
B2_GEN_LEN = 256
B2_ES_PAT  = 2

TASK_PREFIX_STR = TASK_PREFIX


# ── Détection device ──────────────────────────────────────────────────────────


def detect_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── Smoke test ────────────────────────────────────────────────────────────────


def smoke_test() -> None:
    """Vérifie que le pipeline ByT5 tourne sur 50/25 exemples."""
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

    lex_train_raw = {k: v[:50] for k, v in lex_train_raw.items()}
    lex_valid_raw = {k: v[:25] for k, v in lex_valid_raw.items()}
    phr_train_raw = {k: v[:50] for k, v in phr_train_raw.items()}
    phr_valid_raw = {k: v[:25] for k, v in phr_valid_raw.items()}

    smoke_dir = ROOT / "models" / f"{RUN_NAME}_smoke"

    print("\n[SMOKE B1] Stage lexical ByT5…")
    res_b1 = run_stage(
        stage_id="B1-lexical-smoke",
        model_name_or_path=MODEL_NAME,
        train_raw=lex_train_raw,
        valid_raw=lex_valid_raw,
        output_dir=smoke_dir / "stage_b1",
        tokenizer_name=MODEL_NAME,
        num_epochs=1,
        learning_rate=B1_LR,
        batch_size_target=4,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_MAX_TGT,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=B1_GEN_LEN,
        early_stopping_patience=99,
        device_label=device_label,
        wer_metric=wer_metric,
    )

    print("\n[SMOKE B2] Stage phrase ByT5…")
    res_b2 = run_stage(
        stage_id="B2-phrase-smoke",
        model_name_or_path=res_b1["best_ckpt"],
        train_raw=phr_train_raw,
        valid_raw=phr_valid_raw,
        output_dir=smoke_dir / "stage_b2",
        tokenizer_name=MODEL_NAME,
        num_epochs=1,
        learning_rate=B2_LR,
        batch_size_target=4,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_MAX_TGT,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=B2_GEN_LEN,
        early_stopping_patience=99,
        device_label=device_label,
        wer_metric=wer_metric,
    )

    assert res_b1["best_ckpt"], "best_ckpt B1 vide"
    assert res_b2["best_ckpt"], "best_ckpt B2 vide"
    assert "test_seq2seq" not in str(PHR_TRAIN), "PHR_TRAIN pointe vers le test !"

    shutil.rmtree(smoke_dir, ignore_errors=True)
    print("\n[SMOKE ByT5] Toutes les vérifications passées.")


# ── Run complet ───────────────────────────────────────────────────────────────


def full_run() -> None:
    print("=" * 60)
    print(f"Expérience B : {RUN_NAME}")
    print("=" * 60)
    import evaluate

    for p in (LEX_TRAIN, LEX_VALID, PHR_TRAIN, PHR_VALID):
        if not p.exists():
            print(f"[ERREUR] Introuvable : {p}")
            sys.exit(1)

    assert "test_seq2seq" not in str(PHR_TRAIN), "PHR_TRAIN pointe vers le test !"
    assert "test_seq2seq" not in str(PHR_VALID), "PHR_VALID pointe vers le test !"

    device_label = detect_device()
    print(f"Device : {device_label}")
    print(f"max_source_length = {BYT5_MAX_SRC} bytes")
    print(f"max_target_length = {BYT5_MAX_TGT} bytes")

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

    # ── Stage B1 : préentraînement lexical ───────────────────────────────────
    print(f"\n[B1] Préentraînement lexical ByT5 ({B1_EPOCHS} époques max)…")
    res_b1 = run_stage(
        stage_id="B1-lexical",
        model_name_or_path=MODEL_NAME,
        train_raw=lex_train_raw,
        valid_raw=lex_valid_raw,
        output_dir=MODEL_DIR / "stage_b1",
        tokenizer_name=MODEL_NAME,
        num_epochs=B1_EPOCHS,
        learning_rate=B1_LR,
        batch_size_target=B1_BATCH,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_MAX_TGT,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=B1_GEN_LEN,
        early_stopping_patience=B1_ES_PAT,
        device_label=device_label,
        wer_metric=wer_metric,
    )

    # ── Stage B2 : fine-tuning phrase ────────────────────────────────────────
    print(f"\n[B2] Fine-tuning phrase ByT5 ({B2_EPOCHS} époques max)…")
    print(f"  Depuis checkpoint : {res_b1['best_ckpt']}")
    res_b2 = run_stage(
        stage_id="B2-phrase",
        model_name_or_path=res_b1["best_ckpt"],
        train_raw=phr_train_raw,
        valid_raw=phr_valid_raw,
        output_dir=MODEL_DIR / "stage_b2",
        tokenizer_name=MODEL_NAME,
        num_epochs=B2_EPOCHS,
        learning_rate=B2_LR,
        batch_size_target=B2_BATCH,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_MAX_TGT,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=B2_GEN_LEN,
        early_stopping_patience=B2_ES_PAT,
        device_label=device_label,
        wer_metric=wer_metric,
    )

    # ── Copier le meilleur checkpoint ────────────────────────────────────────
    best_ckpt_dir = MODEL_DIR / "best_checkpoint"
    print(f"\n[3] Sauvegarde du meilleur checkpoint → {best_ckpt_dir}")
    if best_ckpt_dir.exists():
        shutil.rmtree(best_ckpt_dir)
    shutil.copytree(res_b2["best_ckpt"], best_ckpt_dir)
    res_b2["tokenizer"].save_pretrained(str(MODEL_DIR / "tokenizer"))

    # ── Prédictions sur la validation phrase ─────────────────────────────────
    print("\n[4] Génération des prédictions sur la validation phrase…")
    pred_rows, global_wer, global_cer = generate_stage_preds(
        res_b2["trainer"], res_b2["tokenizer"],
        phr_valid_raw, wer_metric, cer_metric,
    )
    print(f"  WER validation phrase : {global_wer:.4f}")
    print(f"  CER validation phrase : {global_cer:.4f}")

    # ── Rapports ─────────────────────────────────────────────────────────────
    print("\n[5] Écriture des rapports…")
    write_stage_reports(
        run_name=RUN_NAME,
        reports_dir=REPORTS_DIR,
        stage_a1=res_b1,
        stage_a2=res_b2,
        pred_rows=pred_rows,
        global_wer=global_wer,
        global_cer=global_cer,
        valid_raw=phr_valid_raw,
        model_name=MODEL_NAME,
    )

    # ── Mise à jour leaderboard (lecture du leaderboard existant) ─────────────
    exact_rate = sum(r["exact_match"] for r in pred_rows) / len(pred_rows)

    # Lire les runs déjà enregistrés (expérience A + baseline si présents)
    leaderboard_path = ROOT / "reports" / "experiment_leaderboard.csv"
    existing_runs = []
    if leaderboard_path.exists():
        import csv
        with open(leaderboard_path, encoding="utf-8") as fh:
            existing_runs = list(csv.DictReader(fh))

    # Filtrer les doublons (même run_name) puis ajouter ce run
    existing_runs = [r for r in existing_runs if r["run_name"] != RUN_NAME]
    existing_runs.append({
        "run_name":            RUN_NAME,
        "model_name":          MODEL_NAME,
        "stage1_lexical":      "oui",
        "stage2_phrase":       "oui",
        "replay_lexical":      "non",
        "best_valid_wer":      round(global_wer, 4),
        "best_valid_cer":      round(global_cer, 4),
        "exact_match_valid":   round(exact_rate, 4),
        "train_time_seconds":  round(res_b1["duration"] + res_b2["duration"], 1),
        "device_used":         device_label,
        "best_checkpoint_path": str(best_ckpt_dir),
    })
    update_leaderboard(ROOT / "reports", existing_runs)

    # ── Affichage ─────────────────────────────────────────────────────────────
    print("\n  10 prédictions validation :")
    for r in pred_rows[:10]:
        em = "✓" if r["exact_match"] else "✗"
        print(f"  [{em} WER={r['wer_sentence']:.3f}]")
        print(f"    Réf  : {r['target_text'][:70]}")
        print(f"    Préd : {r['prediction_text'][:70]}")
        print()

    print("=" * 60)
    print(f"WER validation phrase (ByT5) : {global_wer:.4f}")
    print(f"CER validation phrase (ByT5) : {global_cer:.4f}")
    print(f"Baseline WER                 : 0.5009")
    delta = global_wer - 0.5009
    sign  = "amélioration" if delta < 0 else "dégradation"
    print(f"Delta vs baseline            : {delta:+.4f} ({sign})")
    print(f"Checkpoint                   : {best_ckpt_dir}")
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
