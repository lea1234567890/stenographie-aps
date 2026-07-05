#!/usr/bin/env python3
"""
train_multistage_byt5_v2.py — Expérience ByT5-small améliorée (run2).

Amélioration ciblée du meilleur setup actuel (WER valid = 0.1476) :
  - C1 : préentraînement lexical large (50k train / 5k valid)
  - C2a : fine-tuning phrase depuis C1, lr=1e-4, 8 époques
  - C2b : fine-tuning phrase depuis C1, lr=5e-5, 10 époques
  - C3  : (optionnel --replay) fine-tuning avec 20% de batches lexicaux

Note préfixe : même préfixe que run1 ("transcribe steno to french: ").
ByT5 supporte les préfixes textuels. Cohérence garantie entre les runs.

Le test_seq2seq.csv n'est PAS utilisé dans cette étape.

Usage :
    python src/train_multistage_byt5_v2.py             # run complet
    python src/train_multistage_byt5_v2.py --smoke     # smoke test
    python src/train_multistage_byt5_v2.py --replay    # avec lexical replay
"""

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from training_utils import load_seq2seq_csv, TASK_PREFIX
from training_multistage_utils import (
    run_stage, generate_stage_preds, write_stage_reports,
)

# ── Configuration ─────────────────────────────────────────────────────────────

RUN_NAME   = "byt5_small_multistage_run2"
MODEL_NAME = "google/byt5-small"
BASELINE_WER = 0.1476
IMPROVE_THRESHOLD = 0.005   # delta minimum pour déclencher le run de production

# Données
LEX_TRAIN = ROOT / "data" / "processed" / "lexical_pretrain_train_large.csv"
LEX_VALID = ROOT / "data" / "processed" / "lexical_pretrain_valid_large.csv"
PHR_TRAIN = ROOT / "data" / "splits" / "train_seq2seq.csv"
PHR_VALID = ROOT / "data" / "splits" / "valid_seq2seq.csv"

# Répertoires
MODEL_DIR   = ROOT / "models" / RUN_NAME
REPORTS_DIR = ROOT / "reports" / RUN_NAME

# ByT5 : byte-level, séquences plus longues
BYT5_MAX_SRC = 256
BYT5_TGT_C1  = 128   # cibles lexicales courtes → 128 bytes suffisent
BYT5_TGT_C2  = 256   # cibles phrase → 256 bytes

# Hyperparamètres C1 — lexical large
C1_EPOCHS  = 5
C1_LR      = 1e-4
C1_BATCH   = 8
C1_ES_PAT  = 2

# Hyperparamètres C2a — phrase, lr standard
C2A_EPOCHS = 8
C2A_LR     = 1e-4

# Hyperparamètres C2b — phrase, lr réduit
C2B_EPOCHS = 10
C2B_LR     = 5e-5

# Lexical replay : fraction de batches lexicaux injectés dans le fine-tuning phrase
REPLAY_FRACTION = 0.20   # 20% de la taille du phrase train

TASK_PREFIX_STR = TASK_PREFIX


# ── Détection device ──────────────────────────────────────────────────────────


def detect_device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ── Dataset mixte pour lexical replay ────────────────────────────────────────


def build_replay_dataset(phr_raw: dict, lex_raw: dict,
                         replay_fraction: float = REPLAY_FRACTION,
                         seed: int = 42) -> dict:
    """
    Mélange phrase train + ~replay_fraction de batches lexicaux.
    Le valid reste le valid phrase seul (mesure équitable).
    """
    n_phrase = len(phr_raw["source_text"])
    n_replay = int(n_phrase * replay_fraction / (1 - replay_fraction))
    n_replay = min(n_replay, len(lex_raw["source_text"]))

    rng = random.Random(seed)
    lex_indices = list(range(len(lex_raw["source_text"])))
    rng.shuffle(lex_indices)
    sel = lex_indices[:n_replay]

    src_mix = phr_raw["source_text"] + [lex_raw["source_text"][i] for i in sel]
    tgt_mix = phr_raw["target_text"] + [lex_raw["target_text"][i] for i in sel]

    # Mélanger l'ordre
    pairs = list(zip(src_mix, tgt_mix))
    rng.shuffle(pairs)
    src_mix, tgt_mix = zip(*pairs)

    print(f"  Replay dataset : {len(phr_raw['source_text']):,} phrase "
          f"+ {n_replay:,} lexical = {len(src_mix):,} total")
    return {"source_text": list(src_mix), "target_text": list(tgt_mix)}


# ── Sauvegarde checkpoint + tokenizer ────────────────────────────────────────


def save_best(src_ckpt: str, tokenizer, dest_dir: Path) -> None:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(src_ckpt, dest_dir)
    tokenizer.save_pretrained(str(MODEL_DIR / "tokenizer"))
    print(f"  Checkpoint → {dest_dir}")


# ── Leaderboard v2 ────────────────────────────────────────────────────────────


def update_leaderboard_v2(new_runs: list[dict]) -> None:
    """
    Lit l'ancien leaderboard v1 si disponible, ajoute les nouveaux runs,
    écrit experiment_leaderboard_v2.csv + rapports v2.
    """
    fields = [
        "run_name", "model_name", "lexical_dataset_size",
        "stage1_lexical", "stage2_phrase", "lexical_replay",
        "best_valid_wer", "best_valid_cer", "exact_match_valid",
        "training_time_seconds", "device_used", "best_checkpoint_path",
    ]

    # Charger runs historiques depuis leaderboard v1
    lb1_path = ROOT / "reports" / "experiment_leaderboard.csv"
    existing: list[dict] = []
    if lb1_path.exists():
        with open(lb1_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing.append({
                    "run_name":             row["run_name"],
                    "model_name":           row["model_name"],
                    "lexical_dataset_size": "12k" if row.get("stage1_lexical") == "oui" else "0",
                    "stage1_lexical":       row.get("stage1_lexical", "non"),
                    "stage2_phrase":        row.get("stage2_phrase", "oui"),
                    "lexical_replay":       "non",
                    "best_valid_wer":       row["best_valid_wer"],
                    "best_valid_cer":       row.get("best_valid_cer", "n/a"),
                    "exact_match_valid":    row.get("exact_match_valid", "n/a"),
                    "training_time_seconds": row.get("train_time_seconds", "n/a"),
                    "device_used":          row.get("device_used", "mps"),
                    "best_checkpoint_path": row.get("best_checkpoint_path", ""),
                })

    # Supprimer doublons (même run_name)
    new_names = {r["run_name"] for r in new_runs}
    existing  = [r for r in existing if r["run_name"] not in new_names]
    all_runs  = existing + new_runs

    # Écrire CSV
    out_csv = ROOT / "reports" / "experiment_leaderboard_v2.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_runs)

    # Trier par WER
    def _wer(r):
        try: return float(r["best_valid_wer"])
        except: return 999.0

    sorted_runs = sorted(all_runs, key=_wer)
    best = sorted_runs[0]

    # Tableau leaderboard
    lb_lines = []
    for r in sorted_runs:
        wer = _wer(r)
        cer = r.get("best_valid_cer", "n/a")
        em  = r.get("exact_match_valid", "n/a")
        try: cer_s = f"{float(cer):.4f}"
        except: cer_s = str(cer)
        try: em_s = f"{float(em)*100:.2f}%"
        except: em_s = str(em)
        lb_lines.append(
            f"| {r['run_name']} | `{r['model_name']}` | {r['lexical_dataset_size']} | "
            f"**{wer:.4f}** | {cer_s} | {em_s} |"
        )

    lb_str = "\n".join(lb_lines)

    baseline_wer = _wer(next((r for r in all_runs if "baseline" in r["run_name"]), sorted_runs[-1]))
    analysis_lines = []
    for r in sorted_runs:
        if "baseline" not in r["run_name"]:
            delta = _wer(r) - baseline_wer
            sign  = "amélioration" if delta < 0 else "dégradation"
            analysis_lines.append(f"- **{r['run_name']}** : ΔWER = {delta:+.4f} ({sign})")

    improvement_md = (
        "# Rapport d'amélioration — Étape 7 v2\n\n"
        "## Leaderboard (trié par WER validation)\n\n"
        "| Run | Modèle | Lex. size | WER valid | CER valid | Exact Match |\n"
        "|---|---|---|---|---|---|\n"
        f"{lb_str}\n\n"
        "## Analyse vs baseline\n\n"
        "\n".join(analysis_lines) + "\n"
    )
    (ROOT / "reports" / "improvement_report_v2.md").write_text(improvement_md, encoding="utf-8")

    # Sélection
    bwer = _wer(best)
    verdict_map = {
        bwer < 0.15: "**Excellent.** WER < 0.15 — qualité remarquable pour un corpus de 6k phrases.",
        bwer < 0.20: "**Très bon.** WER entre 0.15 et 0.20 — transcription largement utilisable.",
        bwer < 0.30: "**Bon.** WER entre 0.20 et 0.30 — prêt pour l'évaluation finale sur le test.",
        bwer < 0.50: "**Correct.** WER entre 0.30 et 0.50 — bonne baseline.",
    }
    verdict = next((v for k, v in verdict_map.items() if k), "**Limité.** WER > 0.50.")

    delta_vs_run1 = bwer - BASELINE_WER
    decision = (
        f"**Run2 meilleur que run1** (ΔWER = {delta_vs_run1:+.4f}). "
        "Utiliser run2 pour l'évaluation finale."
        if delta_vs_run1 < -IMPROVE_THRESHOLD
        else f"**Pas d'amélioration nette** (ΔWER = {delta_vs_run1:+.4f} < seuil {-IMPROVE_THRESHOLD}). "
        "Garder run1 comme meilleur modèle."
    )

    selection_md = (
        "# Sélection du meilleur modèle — v2\n\n"
        f"**Meilleur run** : `{best['run_name']}`\n\n"
        "| Indicateur | Valeur |\n|---|---|\n"
        f"| Modèle | `{best['model_name']}` |\n"
        f"| WER validation | **{bwer:.4f}** |\n"
        f"| CER validation | {best.get('best_valid_cer', 'n/a')} |\n"
        f"| Exact match | {best.get('exact_match_valid', 'n/a')} |\n"
        f"| Lexical dataset size | {best.get('lexical_dataset_size', '?')} |\n"
        f"| Checkpoint | `{best['best_checkpoint_path']}` |\n\n"
        "## Qualité\n\n"
        f"{verdict}\n\n"
        "## Décision vs run1 (WER 0.1476)\n\n"
        f"{decision}\n\n"
        "> Le test final (`test_seq2seq.csv`) sera évalué uniquement avec "
        "le meilleur checkpoint retenu.\n"
    )
    (ROOT / "reports" / "best_model_selection_v2.md").write_text(selection_md, encoding="utf-8")
    print(f"  experiment_leaderboard_v2.csv → ok")
    print(f"  improvement_report_v2.md      → ok")
    print(f"  best_model_selection_v2.md    → ok")


# ── Résumé console ────────────────────────────────────────────────────────────


def print_summary(results: dict) -> None:
    print("\n" + "=" * 65)
    print("RÉSUMÉ DE L'EXPÉRIENCE RUN2")
    print("=" * 65)
    print(f"  Baseline run1             : WER = {BASELINE_WER:.4f}")
    for name, wer in results.items():
        delta = wer - BASELINE_WER
        sign  = "↓ amélioration" if delta < 0 else "↑ dégradation"
        print(f"  {name:30s}: WER = {wer:.4f}  (Δ = {delta:+.4f}  {sign})")

    best_name = min(results, key=results.get)
    best_wer  = results[best_name]
    delta_best = best_wer - BASELINE_WER

    print(f"\n  Meilleur variant          : {best_name}")
    if delta_best < -IMPROVE_THRESHOLD:
        print(f"  DÉCISION : Amélioration nette ({delta_best:+.4f} ≤ -{IMPROVE_THRESHOLD})")
        print(f"             → Run de production recommandé.")
    else:
        print(f"  DÉCISION : Pas d'amélioration nette ({delta_best:+.4f} > -{IMPROVE_THRESHOLD})")
        print(f"             → Conserver run1 (WER 0.1476).")
    print("=" * 65)


# ── Smoke test ────────────────────────────────────────────────────────────────


def smoke_test() -> None:
    print("=" * 60)
    print(f"SMOKE TEST — {RUN_NAME}")
    print("=" * 60)
    import evaluate

    device_label = detect_device()
    wer_metric   = evaluate.load("wer")

    lex_raw = load_seq2seq_csv(LEX_TRAIN)
    phr_raw = load_seq2seq_csv(PHR_TRAIN)
    val_raw = load_seq2seq_csv(PHR_VALID)

    sub = lambda d, n: {k: v[:n] for k, v in d.items()}
    lex_tr = sub(lex_raw, 50)
    lex_va = sub(lex_raw, 25)
    phr_tr = sub(phr_raw, 50)
    phr_va = sub(val_raw, 25)

    smoke_dir = ROOT / "models" / f"{RUN_NAME}_smoke"

    print("\n[SMOKE C1] Lexical…")
    r_c1 = run_stage("C1-smoke", MODEL_NAME, lex_tr, lex_va,
                     smoke_dir / "c1", MODEL_NAME, 1, C1_LR, 4,
                     BYT5_MAX_SRC, BYT5_TGT_C1, TASK_PREFIX_STR, BYT5_TGT_C1,
                     99, device_label, wer_metric)

    print("\n[SMOKE C2a] Phrase lr=1e-4…")
    r_c2a = run_stage("C2a-smoke", r_c1["best_ckpt"], phr_tr, phr_va,
                      smoke_dir / "c2a", MODEL_NAME, 1, C2A_LR, 4,
                      BYT5_MAX_SRC, BYT5_TGT_C2, TASK_PREFIX_STR, BYT5_TGT_C2,
                      99, device_label, wer_metric)

    print("\n[SMOKE C2b] Phrase lr=5e-5…")
    r_c2b = run_stage("C2b-smoke", r_c1["best_ckpt"], phr_tr, phr_va,
                      smoke_dir / "c2b", MODEL_NAME, 1, C2B_LR, 4,
                      BYT5_MAX_SRC, BYT5_TGT_C2, TASK_PREFIX_STR, BYT5_TGT_C2,
                      99, device_label, wer_metric)

    # Vérifications
    assert r_c1["best_ckpt"] and r_c2a["best_ckpt"] and r_c2b["best_ckpt"]
    assert "test_seq2seq" not in str(PHR_TRAIN)
    assert "test_seq2seq" not in str(PHR_VALID)
    assert all(s.strip() for s in phr_va["source_text"])
    assert all(t.strip() for t in phr_va["target_text"])

    shutil.rmtree(smoke_dir, ignore_errors=True)
    print("\n[SMOKE] Toutes les vérifications passées.")


# ── Run complet ───────────────────────────────────────────────────────────────


def full_run(with_replay: bool = False) -> None:
    print("=" * 65)
    print(f"Expérience : {RUN_NAME}")
    if with_replay:
        print("  Mode : avec lexical replay (20%)")
    print("=" * 65)

    # Vérifications fichiers
    for p in (LEX_TRAIN, LEX_VALID, PHR_TRAIN, PHR_VALID):
        if not p.exists():
            print(f"[ERREUR] Introuvable : {p}")
            sys.exit(1)
    assert "test_seq2seq" not in str(PHR_TRAIN), "PHR_TRAIN pointe vers le test !"
    assert "test_seq2seq" not in str(PHR_VALID), "PHR_VALID pointe vers le test !"

    import evaluate
    device_label = detect_device()
    print(f"Device : {device_label}")

    wer_metric = evaluate.load("wer")
    try:
        cer_metric = evaluate.load("cer")
    except Exception:
        cer_metric = None

    # [1] Chargement
    print("\n[1] Chargement des données…")
    lex_train_raw = load_seq2seq_csv(LEX_TRAIN)
    lex_valid_raw = load_seq2seq_csv(LEX_VALID)
    phr_train_raw = load_seq2seq_csv(PHR_TRAIN)
    phr_valid_raw = load_seq2seq_csv(PHR_VALID)
    print(f"  Lexical train : {len(lex_train_raw['source_text']):,}")
    print(f"  Lexical valid : {len(lex_valid_raw['source_text']):,}")
    print(f"  Phrase  train : {len(phr_train_raw['source_text']):,}")
    print(f"  Phrase  valid : {len(phr_valid_raw['source_text']):,}")

    # [C1] Préentraînement lexical large
    print(f"\n[C1] Préentraînement lexical ({C1_EPOCHS} époques max, lr={C1_LR})…")
    res_c1 = run_stage(
        stage_id="C1-lexical",
        model_name_or_path=MODEL_NAME,
        train_raw=lex_train_raw,
        valid_raw=lex_valid_raw,
        output_dir=MODEL_DIR / "stage_c1",
        tokenizer_name=MODEL_NAME,
        num_epochs=C1_EPOCHS,
        learning_rate=C1_LR,
        batch_size_target=C1_BATCH,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_TGT_C1,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=BYT5_TGT_C1,
        early_stopping_patience=C1_ES_PAT,
        device_label=device_label,
        wer_metric=wer_metric,
    )
    print(f"  C1 best WER lexical : {res_c1['best_wer']:.4f}")
    print(f"  C1 best checkpoint  : {res_c1['best_ckpt']}")

    # [C2a] Fine-tuning phrase lr=1e-4
    print(f"\n[C2a] Fine-tuning phrase ({C2A_EPOCHS} époques, lr={C2A_LR})…")
    res_c2a = run_stage(
        stage_id="C2a-phrase",
        model_name_or_path=res_c1["best_ckpt"],
        train_raw=phr_train_raw,
        valid_raw=phr_valid_raw,
        output_dir=MODEL_DIR / "stage_c2a",
        tokenizer_name=MODEL_NAME,
        num_epochs=C2A_EPOCHS,
        learning_rate=C2A_LR,
        batch_size_target=C1_BATCH,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_TGT_C2,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=BYT5_TGT_C2,
        early_stopping_patience=2,
        device_label=device_label,
        wer_metric=wer_metric,
    )
    print(f"  C2a best WER phrase : {res_c2a['best_wer']:.4f}")

    # [C2b] Fine-tuning phrase lr=5e-5
    print(f"\n[C2b] Fine-tuning phrase ({C2B_EPOCHS} époques, lr={C2B_LR})…")
    res_c2b = run_stage(
        stage_id="C2b-phrase",
        model_name_or_path=res_c1["best_ckpt"],
        train_raw=phr_train_raw,
        valid_raw=phr_valid_raw,
        output_dir=MODEL_DIR / "stage_c2b",
        tokenizer_name=MODEL_NAME,
        num_epochs=C2B_EPOCHS,
        learning_rate=C2B_LR,
        batch_size_target=C1_BATCH,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_TGT_C2,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=BYT5_TGT_C2,
        early_stopping_patience=2,
        device_label=device_label,
        wer_metric=wer_metric,
    )
    print(f"  C2b best WER phrase : {res_c2b['best_wer']:.4f}")

    # [C3 optionnel] Lexical replay depuis C1
    res_c3 = None
    if with_replay:
        print(f"\n[C3] Lexical replay (20% lex + 80% phrase, lr={C2A_LR})…")
        replay_train = build_replay_dataset(phr_train_raw, lex_train_raw)
        res_c3 = run_stage(
            stage_id="C3-replay",
            model_name_or_path=res_c1["best_ckpt"],
            train_raw=replay_train,
            valid_raw=phr_valid_raw,
            output_dir=MODEL_DIR / "stage_c3",
            tokenizer_name=MODEL_NAME,
            num_epochs=C2A_EPOCHS,
            learning_rate=C2A_LR,
            batch_size_target=C1_BATCH,
            max_source_length=BYT5_MAX_SRC,
            max_target_length=BYT5_TGT_C2,
            task_prefix=TASK_PREFIX_STR,
            generation_max_length=BYT5_TGT_C2,
            early_stopping_patience=2,
            device_label=device_label,
            wer_metric=wer_metric,
        )
        print(f"  C3 best WER phrase : {res_c3['best_wer']:.4f}")

    # [4] Sélection du meilleur variant
    candidates = {"C2a": res_c2a, "C2b": res_c2b}
    if res_c3 is not None:
        candidates["C3-replay"] = res_c3
    best_name = min(candidates, key=lambda k: candidates[k]["best_wer"])
    res_best  = candidates[best_name]
    print(f"\n  Meilleur variant : {best_name} (WER = {res_best['best_wer']:.4f})")

    # [5] Copie du meilleur checkpoint
    best_ckpt_dir = MODEL_DIR / "best_checkpoint"
    save_best(res_best["best_ckpt"], res_best["tokenizer"], best_ckpt_dir)

    # [6] Prédictions sur la validation phrase (meilleur variant)
    print("\n[6] Génération des prédictions (meilleur variant)…")
    pred_rows, global_wer, global_cer = generate_stage_preds(
        res_best["trainer"], res_best["tokenizer"],
        phr_valid_raw, wer_metric, cer_metric,
    )
    print(f"  WER validation : {global_wer:.4f}")
    print(f"  CER validation : {global_cer:.4f}")

    # [7] Rapports de l'expérience
    print("\n[7] Écriture des rapports…")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # On réutilise write_stage_reports en mappant C1→stage_a1, best→stage_a2
    write_stage_reports(
        run_name=f"{RUN_NAME}_{best_name}",
        reports_dir=REPORTS_DIR,
        stage_a1=res_c1,
        stage_a2=res_best,
        pred_rows=pred_rows,
        global_wer=global_wer,
        global_cer=global_cer,
        valid_raw=phr_valid_raw,
        model_name=MODEL_NAME,
    )

    # Historiques individuels C2a / C2b
    def _write_hist(rows, name):
        p = REPORTS_DIR / f"training_history_{name}.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["stage", "epoch", "train_loss",
                                               "eval_loss", "eval_wer"])
            w.writeheader(); w.writerows(rows)

    _write_hist(res_c2a["history"], "c2a")
    _write_hist(res_c2b["history"], "c2b")
    if res_c3:
        _write_hist(res_c3["history"], "c3_replay")

    # [8] Leaderboard v2
    print("\n[8] Mise à jour du leaderboard v2…")
    exact_rate = sum(r["exact_match"] for r in pred_rows) / len(pred_rows)
    total_dur  = (res_c1["duration"] + res_best["duration"]
                  + (res_c3["duration"] if res_c3 else 0)
                  + sum(r["duration"] for k, r in candidates.items() if k != best_name))

    new_runs = []
    for variant_name, res_v in candidates.items():
        v_preds, v_wer, v_cer = generate_stage_preds(
            res_v["trainer"], res_v["tokenizer"],
            phr_valid_raw, wer_metric, cer_metric,
        ) if variant_name != best_name else (pred_rows, global_wer, global_cer)
        v_exact = sum(r["exact_match"] for r in v_preds) / len(v_preds)
        new_runs.append({
            "run_name":             f"{RUN_NAME}_{variant_name}",
            "model_name":           MODEL_NAME,
            "lexical_dataset_size": "50k",
            "stage1_lexical":       "oui",
            "stage2_phrase":        "oui",
            "lexical_replay":       "oui" if "replay" in variant_name.lower() else "non",
            "best_valid_wer":       round(res_v["best_wer"], 4),
            "best_valid_cer":       round(v_cer, 4),
            "exact_match_valid":    round(v_exact, 4),
            "training_time_seconds": round(res_c1["duration"] + res_v["duration"], 1),
            "device_used":          device_label,
            "best_checkpoint_path": str(MODEL_DIR / f"stage_{variant_name.lower()}")
                                    if variant_name != best_name
                                    else str(best_ckpt_dir),
        })
    update_leaderboard_v2(new_runs)

    # [9] training_stats.json
    stats = {
        "run_name":             RUN_NAME,
        "model_name":           MODEL_NAME,
        "best_variant":         best_name,
        "stage_c1_epochs":      len(res_c1["history"]),
        "stage_c1_best_wer":    res_c1["best_wer"],
        "stage_c1_duration_s":  round(res_c1["duration"], 1),
        "stage_c2a_best_wer":   res_c2a["best_wer"],
        "stage_c2b_best_wer":   res_c2b["best_wer"],
        "stage_c3_best_wer":    res_c3["best_wer"] if res_c3 else None,
        "best_valid_wer":       round(global_wer, 4),
        "best_valid_cer":       round(global_cer, 4),
        "exact_match_rate":     round(exact_rate, 4),
        "device_used":          device_label,
        "best_checkpoint_path": str(best_ckpt_dir),
        "improvement_vs_run1":  round(global_wer - BASELINE_WER, 4),
        "production_recommended": global_wer < BASELINE_WER - IMPROVE_THRESHOLD,
        "n_params":             res_best["n_params"],
    }
    (REPORTS_DIR / "training_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # [10] Affichage console
    print("\n  10 prédictions validation (meilleur variant) :")
    for r in pred_rows[:10]:
        em = "✓" if r["exact_match"] else "✗"
        print(f"  [{em} WER={r['wer_sentence']:.3f}]")
        print(f"    Réf  : {r['target_text'][:70]}")
        print(f"    Préd : {r['prediction_text'][:70]}")
        print()

    # Courbes C2a / C2b
    print("  Courbe C2a (lr=1e-4) :")
    for h in res_c2a["history"]:
        print(f"    Ép {h['epoch']:4} | train_loss={h['train_loss']} | "
              f"eval_wer={h['eval_wer']}")
    print("  Courbe C2b (lr=5e-5) :")
    for h in res_c2b["history"]:
        print(f"    Ép {h['epoch']:4} | train_loss={h['train_loss']} | "
              f"eval_wer={h['eval_wer']}")

    results = {k: v["best_wer"] for k, v in candidates.items()}
    print_summary(results)

    if stats["production_recommended"]:
        print("\n  → Lancez maintenant : python src/train_multistage_byt5_production.py")


# ── Point d'entrée ────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",  action="store_true", help="Smoke test rapide")
    parser.add_argument("--replay", action="store_true", help="Ajouter lexical replay (C3)")
    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    else:
        full_run(with_replay=args.replay)


if __name__ == "__main__":
    main()
