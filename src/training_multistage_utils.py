"""
training_multistage_utils.py — Moteur générique pour l'entraînement multistage.

Fournit :
  - run_stage()              : une étape d'entraînement (lexical ou phrase)
  - generate_stage_preds()   : prédictions + métriques pour un stage
  - write_stage_reports()    : rapports CSV/JSON/Markdown d'un stage
  - update_leaderboard()     : mise à jour du fichier experiment_leaderboard.csv
  - write_improvement_reports(): rapport global de comparaison
"""

import csv
import json
import time
from pathlib import Path

import numpy as np


# ── Tokenisation ──────────────────────────────────────────────────────────────


def tokenize_dataset(raw_dict: dict, tokenizer, Dataset,
                     max_source_length: int, max_target_length: int,
                     task_prefix: str) -> object:
    """Tokenise un dict {source_text, target_text} en HF Dataset."""
    from training_utils import preprocess_function
    ds = Dataset.from_dict(raw_dict)
    ds = ds.map(
        lambda ex: preprocess_function(
            ex, tokenizer,
            max_source_length, max_target_length, task_prefix,
        ),
        batched=True,
        remove_columns=["source_text", "target_text"],
        desc="Tokenisation",
    )
    return ds


# ── Boucle d'entraînement générique ─────────────────────────────────────────


def run_stage(
    stage_id: str,
    model_name_or_path: str,
    train_raw: dict,
    valid_raw: dict,
    output_dir: Path,
    tokenizer_name: str,
    num_epochs: int,
    learning_rate: float,
    batch_size_target: int,
    max_source_length: int,
    max_target_length: int,
    task_prefix: str,
    generation_max_length: int,
    early_stopping_patience: int,
    device_label: str,
    wer_metric,
) -> dict:
    """
    Lance une étape d'entraînement.

    Paramètres :
        stage_id            : identifiant lisible (ex. "A1-lexical")
        model_name_or_path  : nom HF ou chemin vers checkpoint source
        train_raw / valid_raw : dicts {source_text, target_text}
        output_dir          : répertoire de sauvegarde des checkpoints
        tokenizer_name      : nom HF du tokenizer (toujours l'original)
        batch_size_target   : batch cible (réduit + grad_accum si non-CUDA)

    Retourne un dict avec history, best_checkpoint, duration, batch_train.
    """
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        EarlyStoppingCallback,
        AutoTokenizer,
    )

    print(f"  Chargement du tokenizer : {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    print(f"  Chargement du modèle depuis : {model_name_or_path}")
    # Forcer safetensors si disponible (évite l'erreur CVE-2025-32434 avec torch < 2.6)
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name_or_path, use_safetensors=True
        )
    except Exception:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)

    # Tokenisation
    train_ds = tokenize_dataset(train_raw, tokenizer, Dataset,
                                max_source_length, max_target_length, task_prefix)
    valid_ds = tokenize_dataset(valid_raw, tokenizer, Dataset,
                                max_source_length, max_target_length, task_prefix)
    print(f"  Train : {len(train_ds)} ex. | Valid : {len(valid_ds)} ex.")

    # Batch
    if device_label != "cuda":
        batch_train = min(batch_size_target, 4)
        batch_eval  = min(batch_size_target, 4)
        grad_accum  = max(1, batch_size_target // batch_train)
    else:
        batch_train = batch_size_target
        batch_eval  = batch_size_target
        grad_accum  = 1
    print(f"  Batch : train={batch_train} eval={batch_eval} grad_accum={grad_accum}")

    data_collator = DataCollatorForSeq2Seq(
        tokenizer, model=model,
        label_pad_token_id=-100, pad_to_multiple_of=8,
    )

    vocab_size = tokenizer.vocab_size
    history: list[dict] = []

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds  = np.clip(preds, 0, vocab_size - 1)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        labels = np.clip(labels, 0, vocab_size - 1)
        decoded_preds  = [p.strip() for p in tokenizer.batch_decode(preds,  skip_special_tokens=True)]
        decoded_labels = [l.strip() for l in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        wer = float(wer_metric.compute(predictions=decoded_preds, references=decoded_labels))
        return {"wer": round(wer, 4)}

    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=generation_max_length,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_train,
        per_device_eval_batch_size=batch_eval,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.05,
        seed=42,
        logging_strategy="epoch",
        logging_steps=1,
        report_to="none",
        fp16=False,
        bf16=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Paramètres : {n_params:,}")

    t0 = time.time()
    trainer.train()
    duration = time.time() - t0

    # Historique
    train_losses = {
        log.get("epoch"): round(log.get("loss", float("nan")), 4)
        for log in trainer.state.log_history
        if "loss" in log and "eval_loss" not in log
    }
    for log in trainer.state.log_history:
        if "eval_wer" in log:
            ep = log.get("epoch", "?")
            history.append({
                "stage":      stage_id,
                "epoch":      ep,
                "train_loss": train_losses.get(ep),
                "eval_loss":  round(log.get("eval_loss", float("nan")), 4),
                "eval_wer":   round(log.get("eval_wer",  float("nan")), 4),
            })

    best_ckpt = trainer.state.best_model_checkpoint or str(output_dir / "checkpoint-last")
    best_wer  = min((h["eval_wer"] for h in history if h["eval_wer"] is not None),
                    default=float("nan"))

    print(f"  Stage {stage_id} terminé en {_fmt(duration)} | meilleur WER={best_wer:.4f}")
    return {
        "trainer":      trainer,
        "tokenizer":    tokenizer,
        "history":      history,
        "best_ckpt":    best_ckpt,
        "best_wer":     best_wer,
        "duration":     duration,
        "batch_train":  batch_train,
        "device_label": device_label,
        "n_params":     n_params,
    }


# ── Prédictions de validation ─────────────────────────────────────────────────


def generate_stage_preds(
    trainer,
    tokenizer,
    valid_raw: dict,
    wer_metric,
    cer_metric=None,
) -> tuple[list[dict], float, float]:
    """
    Génère les prédictions sur le valid_raw avec le meilleur modèle du trainer.
    Retourne (rows, global_wer, global_cer).
    """
    from training_utils import compute_wer_sentence, classify_error_type

    predict_results = trainer.predict(
        trainer.eval_dataset,
        metric_key_prefix="predict",
    )
    preds_ids = predict_results.predictions
    if isinstance(preds_ids, tuple):
        preds_ids = preds_ids[0]

    vocab_size = tokenizer.vocab_size
    preds_ids  = np.clip(preds_ids, 0, vocab_size - 1)
    decoded_preds = tokenizer.batch_decode(preds_ids, skip_special_tokens=True)

    sources = valid_raw["source_text"]
    targets = valid_raw["target_text"]

    rows = []
    for src, tgt, pred in zip(sources, targets, decoded_preds):
        pred = pred.strip()
        rows.append({
            "source_text":     src,
            "target_text":     tgt,
            "prediction_text": pred,
            "wer_sentence":    round(compute_wer_sentence(pred, tgt), 4),
            "exact_match":     int(pred == tgt.strip()),
        })

    preds_list = [r["prediction_text"] for r in rows]
    refs_list  = [r["target_text"]     for r in rows]

    global_wer = float(wer_metric.compute(predictions=preds_list, references=refs_list))
    if cer_metric is not None:
        try:
            global_cer = float(cer_metric.compute(predictions=preds_list, references=refs_list))
        except Exception:
            global_cer = float(np.mean([r["wer_sentence"] for r in rows]))
    else:
        global_cer = float(np.mean([r["wer_sentence"] for r in rows]))

    return rows, global_wer, global_cer


# ── Rapports d'un stage ──────────────────────────────────────────────────────


def write_stage_reports(
    run_name: str,
    reports_dir: Path,
    stage_a1: dict,
    stage_a2: dict,
    pred_rows: list[dict],
    global_wer: float,
    global_cer: float,
    valid_raw: dict,
    model_name: str,
) -> None:
    """Écrit tous les rapports pour une expérience multistage."""
    from collections import Counter
    from training_utils import classify_error_type

    reports_dir.mkdir(parents=True, exist_ok=True)

    n_valid = len(pred_rows)
    exact   = sum(r["exact_match"] for r in pred_rows)
    exact_rate = exact / n_valid if n_valid else 0.0

    history_all = stage_a1["history"] + stage_a2["history"]

    # ── training_history_a1.csv / a2.csv ────────────────────────────────────
    _write_csv(
        reports_dir / "training_history_a1.csv",
        stage_a1["history"],
        ["stage", "epoch", "train_loss", "eval_loss", "eval_wer"],
    )
    _write_csv(
        reports_dir / "training_history_a2.csv",
        stage_a2["history"],
        ["stage", "epoch", "train_loss", "eval_loss", "eval_wer"],
    )

    # ── valid_predictions.csv ────────────────────────────────────────────────
    _write_csv(
        reports_dir / "valid_predictions.csv",
        pred_rows,
        ["source_text", "target_text", "prediction_text", "wer_sentence", "exact_match"],
    )

    # ── valid_generation_samples.csv ─────────────────────────────────────────
    samples = sorted(pred_rows, key=lambda r: r["wer_sentence"])[:50]
    _write_csv(
        reports_dir / "valid_generation_samples.csv",
        samples,
        ["source_text", "target_text", "prediction_text", "wer_sentence", "exact_match"],
    )

    # ── valid_error_analysis.csv ─────────────────────────────────────────────
    error_rows = []
    for r in pred_rows:
        err = classify_error_type(r["prediction_text"], r["target_text"])
        error_rows.append({**r, "error_type_guess": err})
    _write_csv(
        reports_dir / "valid_error_analysis.csv",
        error_rows,
        ["source_text", "target_text", "prediction_text",
         "wer_sentence", "exact_match", "error_type_guess"],
    )

    # ── training_stats.json ──────────────────────────────────────────────────
    total_dur = stage_a1["duration"] + stage_a2["duration"]
    stats = {
        "run_name":              run_name,
        "model_name":            model_name,
        "stage1_type":           "lexical",
        "stage1_best_wer":       stage_a1["best_wer"],
        "stage1_epochs":         len(stage_a1["history"]),
        "stage1_duration_s":     round(stage_a1["duration"], 1),
        "stage2_type":           "phrase",
        "stage2_best_wer":       stage_a2["best_wer"],
        "stage2_epochs":         len(stage_a2["history"]),
        "stage2_duration_s":     round(stage_a2["duration"], 1),
        "best_valid_wer":        round(global_wer, 4),
        "best_valid_cer":        round(global_cer, 4),
        "exact_match_rate":      round(exact_rate, 4),
        "device_used":           stage_a2["device_label"],
        "total_training_time_s": round(total_dur, 1),
        "total_training_human":  _fmt(total_dur),
        "best_checkpoint_path":  stage_a2["best_ckpt"],
        "n_params":              stage_a2["n_params"],
    }
    (reports_dir / "training_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── training_report.md ───────────────────────────────────────────────────
    err_counter = Counter(r["error_type_guess"] for r in error_rows)
    err_lines = "\n".join(
        f"| {t} | {c} | {c/n_valid*100:.1f}% |"
        for t, c in err_counter.most_common()
    )
    hist_lines_a1 = "\n".join(
        f"| {h['epoch']} | {h['train_loss']} | {h['eval_loss']} | {h['eval_wer']} |"
        for h in stage_a1["history"]
    )
    hist_lines_a2 = "\n".join(
        f"| {h['epoch']} | {h['train_loss']} | {h['eval_loss']} | {h['eval_wer']} |"
        for h in stage_a2["history"]
    )

    verdict = _verdict(global_wer)

    md = (
        f"# Rapport d'entraînement — {run_name}\n\n"
        "## 1. Configuration\n\n"
        "| Paramètre | Valeur |\n|---|---|\n"
        f"| Modèle | `{model_name}` |\n"
        f"| Paramètres | {stage_a2['n_params']:,} |\n"
        f"| Device | `{stage_a2['device_label']}` |\n"
        f"| Durée totale | {_fmt(total_dur)} |\n\n"
        "## 2. Stage 1 — Préentraînement lexical\n\n"
        f"| Indicateur | Valeur |\n|---|---|\n"
        f"| Train lexical | {len(valid_raw['source_text']):,} paires |\n"
        f"| Époques | {len(stage_a1['history'])} |\n"
        f"| Meilleur WER lexical | {stage_a1['best_wer']:.4f} |\n"
        f"| Durée | {_fmt(stage_a1['duration'])} |\n\n"
        "### Historique stage 1\n\n"
        "| Époque | Train Loss | Eval Loss | Eval WER |\n|---|---|---|---|\n"
        f"{hist_lines_a1}\n\n"
        "## 3. Stage 2 — Fine-tuning phrase\n\n"
        f"| Indicateur | Valeur |\n|---|---|\n"
        f"| Train phrase | {len(valid_raw['source_text']):,} paires (valid) |\n"
        f"| Époques | {len(stage_a2['history'])} |\n"
        f"| Meilleur WER phrase (valid) | **{global_wer:.4f}** |\n"
        f"| CER phrase (valid) | {global_cer:.4f} |\n"
        f"| Exact match | {exact:,} / {n_valid:,} ({exact_rate*100:.2f}%) |\n"
        f"| Durée | {_fmt(stage_a2['duration'])} |\n\n"
        "### Historique stage 2\n\n"
        "| Époque | Train Loss | Eval Loss | Eval WER |\n|---|---|---|---|\n"
        f"{hist_lines_a2}\n\n"
        "## 4. Distribution des erreurs\n\n"
        "| Type | N | % |\n|---|---|---|\n"
        f"{err_lines}\n\n"
        "## 5. Évaluation qualitative\n\n"
        f"{verdict}\n"
    )
    (reports_dir / "training_report.md").write_text(md, encoding="utf-8")


# ── Leaderboard ───────────────────────────────────────────────────────────────


def update_leaderboard(reports_dir_root: Path, runs: list[dict]) -> None:
    """
    Écrit experiment_leaderboard.csv + improvement_report.md + best_model_selection.md.

    `runs` est une liste de dicts avec les champs du leaderboard.
    """
    fields = [
        "run_name", "model_name", "stage1_lexical", "stage2_phrase",
        "replay_lexical", "best_valid_wer", "best_valid_cer",
        "exact_match_valid", "train_time_seconds", "device_used",
        "best_checkpoint_path",
    ]

    reports_dir_root.mkdir(parents=True, exist_ok=True)
    _write_csv(reports_dir_root / "experiment_leaderboard.csv", runs, fields)

    # Trouver le meilleur
    multistage = [r for r in runs if r["run_name"] != "baseline_t5_small_run1"]
    best = min(runs, key=lambda r: float(r["best_valid_wer"]))
    baseline = next((r for r in runs if r["run_name"] == "baseline_t5_small_run1"), None)

    def _fmt_wer(v):
        try:
            return f"{float(v):.4f}"
        except (ValueError, TypeError):
            return str(v)

    lb_lines = "\n".join(
        f"| {r['run_name']} | `{r['model_name']}` | {r['stage1_lexical']} | "
        f"{r['stage2_phrase']} | **{_fmt_wer(r['best_valid_wer'])}** | "
        f"{_fmt_wer(r['best_valid_cer'])} | {float(r['exact_match_valid'])*100:.2f}% |"
        for r in sorted(runs, key=lambda x: float(x["best_valid_wer"]))
        if str(r.get("exact_match_valid", "n/a")) not in ("n/a", "")
    ) + "\n" + "\n".join(
        f"| {r['run_name']} | `{r['model_name']}` | {r['stage1_lexical']} | "
        f"{r['stage2_phrase']} | **{_fmt_wer(r['best_valid_wer'])}** | "
        f"{_fmt_wer(r['best_valid_cer'])} | n/a |"
        for r in sorted(runs, key=lambda x: float(x["best_valid_wer"]))
        if str(r.get("exact_match_valid", "n/a")) in ("n/a", "")
    )

    improvement_md = (
        "# Rapport d'amélioration — Étape 7\n\n"
        "## Leaderboard (trié par WER validation)\n\n"
        "| Run | Modèle | Stage1 Lexical | Stage2 Phrase | WER valid | CER valid | Exact Match |\n"
        "|---|---|---|---|---|---|---|\n"
        f"{lb_lines}\n\n"
        "## Analyse\n\n"
    )

    if baseline:
        base_wer = float(baseline["best_valid_wer"])
        for r in multistage:
            delta = float(r["best_valid_wer"]) - base_wer
            sign  = "amélioration" if delta < 0 else "dégradation"
            improvement_md += (
                f"- **{r['run_name']}** vs baseline : "
                f"ΔWER = {delta:+.4f} ({sign})\n"
            )
    improvement_md += "\n"
    (reports_dir_root / "improvement_report.md").write_text(improvement_md, encoding="utf-8")

    bwer = float(best["best_valid_wer"])
    bcer = float(best["best_valid_cer"]) if str(best.get("best_valid_cer", "n/a")) not in ("n/a", "") else None
    bem  = float(best["exact_match_valid"]) if str(best.get("exact_match_valid", "n/a")) not in ("n/a", "") else None
    verdict_best = _verdict(bwer)
    selection_md = (
        "# Sélection du meilleur modèle\n\n"
        f"**Meilleur run** : `{best['run_name']}`\n\n"
        f"| Indicateur | Valeur |\n|---|---|\n"
        f"| Modèle | `{best['model_name']}` |\n"
        f"| WER validation | **{bwer:.4f}** |\n"
        f"| CER validation | {f'{bcer:.4f}' if bcer is not None else 'n/a'} |\n"
        f"| Exact match | {f'{bem*100:.2f}%' if bem is not None else 'n/a'} |\n"
        f"| Checkpoint | `{best['best_checkpoint_path']}` |\n\n"
        "## Décision\n\n"
        f"{verdict_best}\n\n"
        "> Le test final (`test_seq2seq.csv`) sera évalué uniquement avec ce checkpoint.\n"
    )
    (reports_dir_root / "best_model_selection.md").write_text(selection_md, encoding="utf-8")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _fmt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h{m:02d}m{s:02d}s"


def _verdict(wer: float) -> str:
    if wer < 0.30:
        return ("**Excellent.** WER < 0.30 — le modèle transcrit fidèlement. "
                "Prêt pour l'évaluation finale sur le test.")
    if wer < 0.50:
        return ("**Correct.** WER entre 0.30 et 0.50 — bonne baseline multistage. "
                "Un corpus plus grand ou t5-base améliorerait encore.")
    if wer < 0.60:
        return ("**Partiel.** WER entre 0.50 et 0.60 — progression modeste par rapport "
                "à la baseline. Le préentraînement lexical aide mais le corpus phrase "
                "reste limité.")
    return ("**Limité.** WER > 0.60 — le modèle peine à généraliser. "
            "Envisager plus de données ou un modèle plus grand.")


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
