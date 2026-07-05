#!/usr/bin/env python3
"""
train_t5_small.py — Étape 5 : fine-tuning T5-small sur la tâche sténo → français.

Entraîne google-t5/t5-small sur train_seq2seq.csv,
choisit le meilleur checkpoint selon le WER sur valid_seq2seq.csv,
et produit les fichiers de rapport.

IMPORTANT : test_seq2seq.csv n'est PAS utilisé dans cette étape.

Usage :
    python src/train_t5_small.py
"""

import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from training_utils import (
    TASK_PREFIX,
    load_seq2seq_csv,
    preprocess_function,
    compute_wer_sentence,
    classify_error_type,
)

# ── Chemins ───────────────────────────────────────────────────────────────────

TRAIN_CSV     = ROOT / "data" / "splits" / "train_seq2seq.csv"
VALID_CSV     = ROOT / "data" / "splits" / "valid_seq2seq.csv"
MODEL_DIR     = ROOT / "models" / "t5_small_run1"
BEST_CKPT_DIR = MODEL_DIR / "best_checkpoint"
TOK_DIR       = MODEL_DIR / "tokenizer"
REPORTS_DIR   = ROOT / "reports"

# ── Hyperparamètres ───────────────────────────────────────────────────────────

MODEL_NAME          = "google-t5/t5-small"
TASK_PREFIX_STR     = TASK_PREFIX
MAX_SOURCE_LENGTH   = 128
MAX_TARGET_LENGTH   = 128
NUM_TRAIN_EPOCHS    = 8
LEARNING_RATE       = 1e-4
WEIGHT_DECAY        = 0.01
PER_DEVICE_TRAIN_BS = 8
PER_DEVICE_EVAL_BS  = 8
GRAD_ACCUM_STEPS    = 1   # ajusté si OOM
SAVE_TOTAL_LIMIT    = 2
EARLY_STOPPING_PAT  = 2
GENERATION_MAX_LEN  = 128
RANDOM_SEED         = 42

# ── I/O ───────────────────────────────────────────────────────────────────────


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── Imports lourds (après vérifications) ─────────────────────────────────────


def import_libs():
    """Importe les librairies ML et retourne les composants nécessaires."""
    import torch
    import evaluate
    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        EarlyStoppingCallback,
        set_seed,
    )

    set_seed(RANDOM_SEED)

    # Device
    if torch.backends.mps.is_available():
        device_label = "mps"
    else:
        device_label = "cpu"

    print(f"    Device : {device_label}")

    wer_metric = evaluate.load("wer")

    return (
        torch, evaluate, Dataset,
        AutoTokenizer, AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq, Seq2SeqTrainer,
        Seq2SeqTrainingArguments, EarlyStoppingCallback,
        device_label, wer_metric,
    )


# ── Tokenisation ──────────────────────────────────────────────────────────────


def tokenize_dataset(raw_dict: dict, tokenizer, Dataset) -> object:
    ds = Dataset.from_dict(raw_dict)
    ds = ds.map(
        lambda ex: preprocess_function(
            ex, tokenizer,
            MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH,
            TASK_PREFIX_STR,
        ),
        batched=True,
        remove_columns=["source_text", "target_text"],
        desc="Tokenisation",
    )
    return ds


# ── Entraînement ──────────────────────────────────────────────────────────────


def train(
    train_ds, valid_ds, tokenizer,
    AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
    Seq2SeqTrainer, Seq2SeqTrainingArguments,
    EarlyStoppingCallback, wer_metric, device_label,
    output_dir: Path,
) -> tuple:
    """
    Lance l'entraînement et retourne (trainer, history, best_ckpt, duration_s).
    """
    import torch

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
    )

    # ── compute_metrics ───────────────────────────────────────────────────────

    history: list[dict] = []

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        # Clip prediction IDs (peuvent dépasser vocab_size avec MPS)
        vocab_size = tokenizer.vocab_size
        preds = np.clip(preds, 0, vocab_size - 1)

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        labels = np.clip(labels, 0, vocab_size - 1)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        wer_score = wer_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels,
        )
        return {"wer": round(float(wer_score), 4)}

    # ── TrainingArguments ────────────────────────────────────────────────────

    # Détecter OOM potentiel : réduire batch_size si nécessaire
    batch_train = PER_DEVICE_TRAIN_BS
    batch_eval  = PER_DEVICE_EVAL_BS
    grad_accum  = GRAD_ACCUM_STEPS

    # Pour MPS ou CPU avec peu de RAM : utiliser batch=4 + accum=2
    if device_label != "cuda":
        batch_train = 4
        batch_eval  = 4
        grad_accum  = 2
        print(f"    Batch ajusté : train={batch_train}, eval={batch_eval}, "
              f"grad_accum={grad_accum}")

    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),

        # Stratégie d'évaluation / sauvegarde
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,

        # Génération
        predict_with_generate=True,
        generation_max_length=GENERATION_MAX_LEN,

        # Hyperparamètres
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=batch_train,
        per_device_eval_batch_size=batch_eval,
        gradient_accumulation_steps=grad_accum,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=0.05,

        # Reproductibilité & logging
        seed=RANDOM_SEED,
        logging_strategy="epoch",
        logging_steps=1,
        report_to="none",

        # Pas de fp16 sur MPS / CPU
        fp16=False,
        bf16=False,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PAT)],
    )

    print(f"    {sum(p.numel() for p in model.parameters()):,} paramètres")
    print(f"    Entraînement : {NUM_TRAIN_EPOCHS} époques max | "
          f"early stopping patience={EARLY_STOPPING_PAT}")

    t0 = time.time()
    trainer.train()
    duration = time.time() - t0

    # Récupération de l'historique depuis les logs
    for log in trainer.state.log_history:
        if "eval_wer" in log:
            epoch = log.get("epoch", "?")
            history.append({
                "epoch":    epoch,
                "eval_loss": round(log.get("eval_loss", float("nan")), 4),
                "eval_wer":  round(log.get("eval_wer", float("nan")), 4),
                "train_loss": None,  # rempli ci-dessous
            })

    # Associer train_loss à chaque époque
    train_losses = {
        log.get("epoch"): round(log.get("loss", float("nan")), 4)
        for log in trainer.state.log_history
        if "loss" in log and "eval_loss" not in log
    }
    for h in history:
        h["train_loss"] = train_losses.get(h["epoch"], None)

    best_ckpt = trainer.state.best_model_checkpoint or str(output_dir / "checkpoint-last")
    return trainer, history, best_ckpt, duration, batch_train


# ── Prédictions sur la validation ─────────────────────────────────────────────


def generate_valid_predictions(
    trainer, valid_raw: dict, tokenizer, wer_metric,
) -> tuple[list[dict], float]:
    """
    Génère les prédictions sur l'ensemble de validation et calcule le WER global.
    Retourne (rows_for_csv, global_wer).
    """
    print("[4] Génération des prédictions sur la validation…")
    from datasets import Dataset as DS

    valid_ds_raw = DS.from_dict(valid_raw)
    predict_results = trainer.predict(
        trainer.eval_dataset,
        metric_key_prefix="predict",
    )

    preds_ids = predict_results.predictions
    if isinstance(preds_ids, tuple):
        preds_ids = preds_ids[0]

    vocab_size = tokenizer.vocab_size
    preds_ids = np.clip(preds_ids, 0, vocab_size - 1)
    decoded_preds = tokenizer.batch_decode(preds_ids, skip_special_tokens=True)

    sources  = valid_raw["source_text"]
    targets  = valid_raw["target_text"]

    rows = []
    for src, tgt, pred in zip(sources, targets, decoded_preds):
        pred = pred.strip()
        wer_sent = compute_wer_sentence(pred, tgt)
        rows.append({
            "source_text":      src,
            "target_text":      tgt,
            "prediction_text":  pred,
            "wer_sentence":     round(wer_sent, 4),
            "exact_match":      int(pred == tgt.strip()),
        })

    global_wer = wer_metric.compute(
        predictions=[r["prediction_text"] for r in rows],
        references=[r["target_text"]      for r in rows],
    )
    print(f"    WER global validation : {global_wer:.4f}")
    return rows, float(global_wer)


# ── Sauvegarde du meilleur modèle ─────────────────────────────────────────────


def save_best_model(trainer, tokenizer, best_ckpt: str) -> None:
    """Copie le meilleur checkpoint et sauvegarde le tokenizer."""
    BEST_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    TOK_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[5] Sauvegarde du meilleur checkpoint…")
    print(f"    Source : {best_ckpt}")

    trainer.save_model(str(BEST_CKPT_DIR))
    tokenizer.save_pretrained(str(TOK_DIR))

    print(f"    Modèle → {BEST_CKPT_DIR}")
    print(f"    Tokenizer → {TOK_DIR}")


# ── Rapports ──────────────────────────────────────────────────────────────────


def write_all_reports(
    train_raw: dict,
    valid_raw: dict,
    history: list[dict],
    pred_rows: list[dict],
    global_wer: float,
    best_ckpt: str,
    duration: float,
    batch_train: int,
    device_label: str,
) -> None:
    print("[6] Écriture des rapports…")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    n_train = len(train_raw["source_text"])
    n_valid = len(valid_raw["source_text"])

    # ── training_history.csv ─────────────────────────────────────────────────
    write_csv(
        REPORTS_DIR / "training_history.csv",
        history,
        ["epoch", "train_loss", "eval_loss", "eval_wer"],
    )

    # ── valid_predictions.csv ────────────────────────────────────────────────
    write_csv(
        REPORTS_DIR / "valid_predictions.csv",
        pred_rows,
        ["source_text", "target_text", "prediction_text", "wer_sentence", "exact_match"],
    )

    # ── valid_generation_samples.csv (50 exemples lisibles) ─────────────────
    sample_rows = sorted(pred_rows, key=lambda r: r["wer_sentence"])[:50]
    write_csv(
        REPORTS_DIR / "valid_generation_samples.csv",
        sample_rows,
        ["source_text", "target_text", "prediction_text", "wer_sentence", "exact_match"],
    )

    # ── valid_error_analysis.csv ─────────────────────────────────────────────
    error_rows = []
    for r in pred_rows:
        err_type = classify_error_type(r["prediction_text"], r["target_text"])
        error_rows.append({
            "source_text":      r["source_text"],
            "target_text":      r["target_text"],
            "prediction_text":  r["prediction_text"],
            "wer_sentence":     r["wer_sentence"],
            "exact_match":      r["exact_match"],
            "error_type_guess": err_type,
        })
    write_csv(
        REPORTS_DIR / "valid_error_analysis.csv",
        error_rows,
        ["source_text", "target_text", "prediction_text",
         "wer_sentence", "exact_match", "error_type_guess"],
    )

    # ── training_stats.json ──────────────────────────────────────────────────
    best_epoch_row = min(history, key=lambda h: h["eval_wer"]) if history else {}
    best_wer   = best_epoch_row.get("eval_wer", global_wer)
    best_epoch = best_epoch_row.get("epoch", "?")

    stats = {
        "model_name":           MODEL_NAME,
        "train_size":           n_train,
        "valid_size":           n_valid,
        "epochs_requested":     NUM_TRAIN_EPOCHS,
        "epochs_completed":     len(history),
        "learning_rate":        LEARNING_RATE,
        "batch_size":           batch_train,
        "gradient_accumulation": GRAD_ACCUM_STEPS if device_label == "cuda" else 2,
        "best_checkpoint_path": str(BEST_CKPT_DIR),
        "best_valid_wer":       best_wer,
        "best_epoch":           best_epoch,
        "final_valid_wer":      round(global_wer, 4),
        "device_used":          device_label,
        "training_time_seconds": round(duration, 1),
        "training_time_human":  _fmt_duration(duration),
        "early_stopping_patience": EARLY_STOPPING_PAT,
    }
    (REPORTS_DIR / "training_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── training_args.json ───────────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "training_args.json").write_text(
        json.dumps({
            "model": MODEL_NAME, "task_prefix": TASK_PREFIX_STR,
            "max_source_length": MAX_SOURCE_LENGTH,
            "max_target_length": MAX_TARGET_LENGTH,
            "num_epochs": NUM_TRAIN_EPOCHS, "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_train": batch_train, "batch_eval": PER_DEVICE_EVAL_BS,
            "seed": RANDOM_SEED,
        }, indent=2),
        encoding="utf-8",
    )

    # ── training_report.md ───────────────────────────────────────────────────
    _write_md_report(
        n_train, n_valid, history, global_wer,
        best_wer, best_epoch, duration, device_label, batch_train, error_rows,
    )

    print(f"    training_report.md   → {REPORTS_DIR / 'training_report.md'}")
    print(f"    training_stats.json  → {REPORTS_DIR / 'training_stats.json'}")
    print(f"    training_history.csv → {REPORTS_DIR / 'training_history.csv'}")


def _fmt_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h{m:02d}m{s:02d}s"


def _write_md_report(
    n_train, n_valid, history, global_wer,
    best_wer, best_epoch, duration, device_label, batch_train, error_rows,
) -> None:
    from collections import Counter

    # Historique
    hist_lines = "\n".join(
        f"| {h['epoch']} | {h['train_loss']} | {h['eval_loss']} | {h['eval_wer']} |"
        for h in history
    )

    # Stabilité : écart entre le WER min et max
    wers = [h["eval_wer"] for h in history if h["eval_wer"] is not None]
    stability = ""
    if len(wers) >= 2:
        wer_range = max(wers) - min(wers)
        if wer_range < 0.05:
            stability = "Entraînement **stable** : faible variance du WER validation."
        elif wer_range < 0.15:
            stability = "Entraînement **légèrement variable** : quelques oscillations du WER."
        else:
            stability = "Entraînement **instable** : forte variance du WER validation."

    # Distribution des types d'erreur
    err_counter = Counter(r["error_type_guess"] for r in error_rows)
    err_lines = "\n".join(
        f"| {t} | {n} | {n/len(error_rows)*100:.1f}% |"
        for t, n in err_counter.most_common()
    ) if error_rows else ""

    exact = sum(r["exact_match"] for r in error_rows)
    pct_exact = exact / len(error_rows) * 100 if error_rows else 0

    # Verdict
    if best_wer < 0.30:
        verdict = (
            "**Modèle exploitable.** WER validation < 0.30. "
            "On peut passer à l'étape 6 (évaluation sur le test final)."
        )
    elif best_wer < 0.60:
        verdict = (
            "**Modèle partiellement exploitable.** WER validation entre 0.30 et 0.60. "
            "Acceptable pour une première baseline. "
            "Envisager plus d'époques ou un modèle plus grand pour améliorer."
        )
    else:
        verdict = (
            "**Modèle peu exploitable.** WER validation > 0.60. "
            "Revoir les hyperparamètres, augmenter le corpus ou utiliser t5-base."
        )

    # Quelques exemples de prédictions (bonnes et mauvaises)
    good = [r for r in error_rows if r["exact_match"]][:3]
    bad  = sorted(error_rows, key=lambda r: -r["wer_sentence"])[:3]
    good_lines = "\n".join(
        f"  - **Sténo** : `{r['source_text'][:60]}`\n"
        f"    **Réf** : {r['target_text']}\n"
        f"    **Préd** : {r['prediction_text']}"
        for r in good
    ) or "  _(aucune prédiction exacte)_"
    bad_lines = "\n".join(
        f"  - **Sténo** : `{r['source_text'][:60]}`\n"
        f"    **Réf** : {r['target_text']}\n"
        f"    **Préd** : {r['prediction_text']} *(WER={r['wer_sentence']})*"
        for r in bad
    ) or "  _(aucune)_"

    md = (
        "# Rapport d'entraînement — Étape 5 (T5-small)\n\n"
        "## 1. Configuration\n\n"
        "| Paramètre | Valeur |\n|---|---|\n"
        f"| Modèle | `{MODEL_NAME}` |\n"
        f"| Train | {n_train:,} paires |\n"
        f"| Validation | {n_valid:,} paires |\n"
        f"| Device | `{device_label}` |\n"
        f"| Époques demandées | {NUM_TRAIN_EPOCHS} |\n"
        f"| Époques complétées | {len(history)} |\n"
        f"| Learning rate | {LEARNING_RATE} |\n"
        f"| Batch size | {batch_train} |\n"
        f"| Weight decay | {WEIGHT_DECAY} |\n"
        f"| Early stopping patience | {EARLY_STOPPING_PAT} |\n"
        f"| Durée entraînement | {_fmt_duration(duration)} |\n\n"
        "## 2. Historique d'entraînement\n\n"
        "| Époque | Train Loss | Eval Loss | Eval WER |\n|---|---|---|---|\n"
        f"{hist_lines}\n\n"
        "## 3. Stabilité de l'entraînement\n\n"
        f"{stability}\n\n"
        "## 4. Résultats sur la validation\n\n"
        "| Indicateur | Valeur |\n|---|---|\n"
        f"| Meilleur WER validation | **{best_wer:.4f}** |\n"
        f"| Meilleure époque | {best_epoch} |\n"
        f"| WER final (après entraînement) | {global_wer:.4f} |\n"
        f"| Exact match | {exact:,} / {len(error_rows):,} ({pct_exact:.1f}%) |\n\n"
        "## 5. Distribution des types d'erreur\n\n"
        "| Type | N | % |\n|---|---|---|\n"
        f"{err_lines}\n\n"
        "## 6. Exemples de bonnes prédictions\n\n"
        f"{good_lines}\n\n"
        "## 7. Exemples d'erreurs typiques\n\n"
        f"{bad_lines}\n\n"
        "## 8. Décision finale\n\n"
        f"{verdict}\n"
    )
    (REPORTS_DIR / "training_report.md").write_text(md, encoding="utf-8")


# ── Affichage console ─────────────────────────────────────────────────────────


def print_10_predictions(pred_rows: list[dict]) -> None:
    print("\n  10 prédictions validation :")
    for r in pred_rows[:10]:
        em = "✓" if r["exact_match"] else "✗"
        print(f"  [{em} WER={r['wer_sentence']:.3f}]")
        print(f"    Réf  : {r['target_text'][:70]}")
        print(f"    Préd : {r['prediction_text'][:70]}")
        print()


def print_history_curve(history: list[dict]) -> None:
    print("\n  Courbe train_loss / eval_loss / eval_wer :")
    header = f"{'Ép':>4}  {'train_loss':>10}  {'eval_loss':>10}  {'eval_wer':>9}"
    print(f"  {header}")
    for h in history:
        tl = f"{h['train_loss']:.4f}" if h["train_loss"] is not None else "  —   "
        el = f"{h['eval_loss']:.4f}" if h["eval_loss"] is not None else "  —   "
        ew = f"{h['eval_wer']:.4f}"  if h["eval_wer"]  is not None else "  —   "
        print(f"  {str(h['epoch']):>4}  {tl:>10}  {el:>10}  {ew:>9}")


# ── Point d'entrée ────────────────────────────────────────────────────────────


def main() -> None:
    print("=" * 65)
    print("Étape 5 : fine-tuning T5-small (sténo → français)")
    print("=" * 65)

    for p in (TRAIN_CSV, VALID_CSV):
        if not p.exists():
            print(f"[ERREUR] Fichier introuvable : {p}")
            sys.exit(1)

    # [1] Chargement
    print("[1] Chargement des données…")
    train_raw = load_seq2seq_csv(TRAIN_CSV)
    valid_raw = load_seq2seq_csv(VALID_CSV)
    print(f"    Train : {len(train_raw['source_text']):,} paires")
    print(f"    Valid : {len(valid_raw['source_text']):,} paires")

    # [2] Imports et tokenizer
    print("[2] Chargement du tokenizer et du modèle…")
    (
        torch, evaluate_lib, Dataset,
        AutoTokenizer, AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq, Seq2SeqTrainer,
        Seq2SeqTrainingArguments, EarlyStoppingCallback,
        device_label, wer_metric,
    ) = import_libs()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"    Tokenizer : {MODEL_NAME}")

    # [3] Tokenisation
    print("[3] Tokenisation des datasets…")
    train_ds = tokenize_dataset(train_raw, tokenizer, Dataset)
    valid_ds = tokenize_dataset(valid_raw, tokenizer, Dataset)
    print(f"    Train tokenisé : {len(train_ds)} exemples")
    print(f"    Valid tokenisé : {len(valid_ds)} exemples")

    # [4] Entraînement
    print(f"\n[4] Entraînement ({NUM_TRAIN_EPOCHS} époques max)…")
    ckpt_dir = MODEL_DIR / "checkpoints"
    trainer, history, best_ckpt, duration, batch_train = train(
        train_ds, valid_ds, tokenizer,
        AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
        Seq2SeqTrainer, Seq2SeqTrainingArguments,
        EarlyStoppingCallback, wer_metric, device_label,
        ckpt_dir,
    )
    print(f"\n    Entraînement terminé en {_fmt_duration(duration)}")

    # [5] Prédictions sur la validation
    pred_rows, global_wer = generate_valid_predictions(
        trainer, valid_raw, tokenizer, wer_metric,
    )

    # [6] Sauvegarde meilleur modèle
    save_best_model(trainer, tokenizer, best_ckpt)

    # [7] Rapports
    write_all_reports(
        train_raw, valid_raw, history, pred_rows,
        global_wer, best_ckpt, duration, batch_train, device_label,
    )

    # [8] Affichage console
    print_10_predictions(pred_rows)
    print_history_curve(history)

    best_wer = min((h["eval_wer"] for h in history if h["eval_wer"] is not None),
                   default=global_wer)
    print("\n" + "=" * 65)
    print(f"Meilleur WER validation : {best_wer:.4f}")
    print(f"Durée totale            : {_fmt_duration(duration)}")
    print(f"Modèle sauvegardé       : {BEST_CKPT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
