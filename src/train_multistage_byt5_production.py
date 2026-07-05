#!/usr/bin/env python3
"""
train_multistage_byt5_production.py — Run de production final ByT5-small.

Lance uniquement si run2 a amélioré le WER validation d'au moins 0.005
par rapport à run1 (WER baseline = 0.1476).

Stratégie :
  1. Fusion train_seq2seq.csv + valid_seq2seq.csv → trainval_seq2seq.csv
  2. Stage lex : préentraînement lexical (50k, même config que C1 du gagnant)
  3. Stage phrase : fine-tuning sur trainval (même config que le variant gagnant)
  4. Sauvegarde : models/byt5_small_multistage_run2_final/best_checkpoint/

Le test_seq2seq.csv n'est PAS utilisé.

Usage :
    python src/train_multistage_byt5_production.py          # auto-détecte le gagnant
    python src/train_multistage_byt5_production.py --force  # ignore le seuil d'amélioration
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from training_utils import load_seq2seq_csv, TASK_PREFIX
from training_multistage_utils import run_stage, generate_stage_preds

# ── Configuration ─────────────────────────────────────────────────────────────

RUN_NAME_SRC  = "byt5_small_multistage_run2"
RUN_NAME_PROD = "byt5_small_multistage_run2_final"
MODEL_NAME    = "google/byt5-small"
BASELINE_WER  = 0.1476
IMPROVE_THRESHOLD = 0.005

# Données
LEX_TRAIN  = ROOT / "data" / "processed" / "lexical_pretrain_train_large.csv"
LEX_VALID  = ROOT / "data" / "processed" / "lexical_pretrain_valid_large.csv"
PHR_TRAIN  = ROOT / "data" / "splits" / "train_seq2seq.csv"
PHR_VALID  = ROOT / "data" / "splits" / "valid_seq2seq.csv"
TRAINVAL   = ROOT / "data" / "splits" / "trainval_seq2seq.csv"

# Répertoires
MODEL_DIR   = ROOT / "models" / RUN_NAME_PROD
REPORTS_DIR = ROOT / "reports"

BYT5_MAX_SRC = 256
BYT5_TGT_C1  = 128
BYT5_TGT_C2  = 256
TASK_PREFIX_STR = TASK_PREFIX


# ── Lecture des stats du run2 ─────────────────────────────────────────────────


def read_run2_stats() -> dict | None:
    stats_path = ROOT / "reports" / RUN_NAME_SRC / "training_stats.json"
    if not stats_path.exists():
        return None
    with open(stats_path, encoding="utf-8") as f:
        return json.load(f)


def determine_best_config(stats: dict) -> dict:
    """
    Lit les stats du run2 pour choisir le variant gagnant et sa config.
    Retourne un dict avec num_epochs et learning_rate pour le stage phrase.
    """
    best = stats.get("best_variant", "C2a")
    if "C2b" in best:
        return {"num_epochs": 10, "lr": 5e-5, "variant": "C2b"}
    if "replay" in best.lower() or "C3" in best:
        return {"num_epochs": 8,  "lr": 1e-4, "variant": "C3"}
    return {"num_epochs": 8, "lr": 1e-4, "variant": "C2a"}


# ── Fusion train + valid ──────────────────────────────────────────────────────


def build_trainval() -> dict:
    """Fusionne train_seq2seq + valid_seq2seq et écrit trainval_seq2seq.csv."""
    train_raw = load_seq2seq_csv(PHR_TRAIN)
    valid_raw = load_seq2seq_csv(PHR_VALID)

    sources = train_raw["source_text"] + valid_raw["source_text"]
    targets = train_raw["target_text"] + valid_raw["target_text"]

    # Déduplique (au cas où)
    seen = set()
    src_out, tgt_out = [], []
    for s, t in zip(sources, targets):
        if (s, t) not in seen:
            seen.add((s, t))
            src_out.append(s)
            tgt_out.append(t)

    TRAINVAL.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAINVAL, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source_text", "target_text"])
        w.writeheader()
        for s, t in zip(src_out, tgt_out):
            w.writerow({"source_text": s, "target_text": t})

    print(f"  trainval_seq2seq.csv : {len(src_out):,} paires "
          f"(train={len(train_raw['source_text'])}, valid={len(valid_raw['source_text'])})")
    assert "test" not in str(PHR_TRAIN), "PHR_TRAIN pointe vers le test !"
    assert "test" not in str(PHR_VALID), "PHR_VALID pointe vers le test !"

    return {"source_text": src_out, "target_text": tgt_out}


# ── Rapport de production ─────────────────────────────────────────────────────


def write_production_report(stats_run2: dict, config: dict,
                             best_ckpt: Path, wer_trainval: float) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md = (
        "# Rapport de production — ByT5-small run2 final\n\n"
        "## 1. Contexte\n\n"
        f"Ce run de production entraîne le modèle gagnant sur **train + valid** "
        f"(sans utiliser le test), pour maximiser les données d'entraînement "
        f"avant l'évaluation finale.\n\n"
        "## 2. Configuration\n\n"
        "| Paramètre | Valeur |\n|---|---|\n"
        f"| Modèle | `{MODEL_NAME}` |\n"
        f"| Variant gagnant | `{config['variant']}` |\n"
        f"| WER gagnant (sur valid) | {stats_run2.get('best_valid_wer', '?')} |\n"
        f"| Amélioration vs run1 | {stats_run2.get('improvement_vs_run1', '?'):+.4f} |\n"
        f"| Stage 1 lexical | 50k paires, 5 époques max |\n"
        f"| Stage 2 phrase | train+valid = 7001 paires, {config['num_epochs']} époques |\n"
        f"| Learning rate phase 2 | {config['lr']} |\n"
        f"| WER approximatif sur trainval | ~{wer_trainval:.4f} (overfitting attendu) |\n\n"
        "## 3. Checkpoint de production\n\n"
        f"`{best_ckpt}`\n\n"
        "## 4. Prochaine étape\n\n"
        "Ce checkpoint est prêt pour l'évaluation finale sur `test_seq2seq.csv`.\n\n"
        "```bash\n"
        "python src/evaluate_on_test.py  # adapter CKPT_DIR si nécessaire\n"
        "```\n\n"
        "> **Important** : le test n'a pas été utilisé pour entraîner ce modèle.\n"
    )
    (REPORTS_DIR / "production_readiness_report.md").write_text(md, encoding="utf-8")
    print(f"  production_readiness_report.md → ok")


# ── Point d'entrée ────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="Ignore le seuil d'amélioration")
    args = parser.parse_args()

    print("=" * 65)
    print(f"Run de production : {RUN_NAME_PROD}")
    print("=" * 65)

    # [0] Vérifier que le run2 a été lancé
    stats_run2 = read_run2_stats()
    if stats_run2 is None:
        print("[ERREUR] Aucun résultat run2 trouvé. Lancez d'abord "
              "train_multistage_byt5_v2.py.")
        sys.exit(1)

    best_wer = float(stats_run2.get("best_valid_wer", 999))
    delta    = best_wer - BASELINE_WER
    print(f"\n  Run2 best WER validation : {best_wer:.4f}")
    print(f"  Baseline run1 WER        : {BASELINE_WER:.4f}")
    print(f"  Delta                    : {delta:+.4f}")

    if not args.force and delta > -IMPROVE_THRESHOLD:
        print(f"\n  Seuil d'amélioration non atteint ({delta:+.4f} > -{IMPROVE_THRESHOLD}).")
        print("  → Conserver run1 comme meilleur modèle.")
        print("  → Utilisez --force pour forcer le run de production quand même.")
        sys.exit(0)

    print("\n  → Amélioration suffisante. Lancement du run de production.")

    # Configuration du variant gagnant
    config = determine_best_config(stats_run2)
    print(f"\n  Variant gagnant : {config['variant']} "
          f"(lr={config['lr']}, {config['num_epochs']} époques phrase)")

    import evaluate
    import torch
    device_label = "mps" if torch.backends.mps.is_available() else "cpu"
    wer_metric = evaluate.load("wer")
    try:
        cer_metric = evaluate.load("cer")
    except Exception:
        cer_metric = None

    # [1] Fusion train + valid
    print("\n[1] Construction de trainval_seq2seq.csv…")
    trainval_raw = build_trainval()
    lex_train_raw = load_seq2seq_csv(LEX_TRAIN)
    lex_valid_raw = load_seq2seq_csv(LEX_VALID)
    print(f"  Trainval : {len(trainval_raw['source_text']):,} paires")

    # [2] Stage lexical (même config C1)
    print(f"\n[2] Préentraînement lexical (50k, 5 époques max)…")
    res_lex = run_stage(
        stage_id="Lex-prod",
        model_name_or_path=MODEL_NAME,
        train_raw=lex_train_raw,
        valid_raw=lex_valid_raw,
        output_dir=MODEL_DIR / "stage_lex",
        tokenizer_name=MODEL_NAME,
        num_epochs=5,
        learning_rate=1e-4,
        batch_size_target=8,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_TGT_C1,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=BYT5_TGT_C1,
        early_stopping_patience=2,
        device_label=device_label,
        wer_metric=wer_metric,
    )
    print(f"  Lex WER : {res_lex['best_wer']:.4f}")

    # [3] Stage phrase final sur trainval
    print(f"\n[3] Fine-tuning phrase sur trainval "
          f"({config['num_epochs']} époques, lr={config['lr']})…")
    # Pour ce run de production, on utilise trainval comme train ET comme valid
    # (l'overfitting est attendu — on veut maximiser l'apprentissage)
    res_phrase = run_stage(
        stage_id="Phrase-prod",
        model_name_or_path=res_lex["best_ckpt"],
        train_raw=trainval_raw,
        valid_raw=trainval_raw,   # valid = train (run de production)
        output_dir=MODEL_DIR / "stage_phrase",
        tokenizer_name=MODEL_NAME,
        num_epochs=config["num_epochs"],
        learning_rate=config["lr"],
        batch_size_target=8,
        max_source_length=BYT5_MAX_SRC,
        max_target_length=BYT5_TGT_C2,
        task_prefix=TASK_PREFIX_STR,
        generation_max_length=BYT5_TGT_C2,
        early_stopping_patience=99,   # pas d'early stopping : on veut toutes les époques
        device_label=device_label,
        wer_metric=wer_metric,
    )
    print(f"  Phrase WER (trainval, indicatif) : {res_phrase['best_wer']:.4f}")

    # [4] Sauvegarde
    best_ckpt_dir = MODEL_DIR / "best_checkpoint"
    print(f"\n[4] Sauvegarde → {best_ckpt_dir}")
    if best_ckpt_dir.exists():
        shutil.rmtree(best_ckpt_dir)
    shutil.copytree(res_phrase["best_ckpt"], best_ckpt_dir)
    res_phrase["tokenizer"].save_pretrained(str(MODEL_DIR / "tokenizer"))

    # [5] Rapport
    print("\n[5] Rapport de production…")
    write_production_report(stats_run2, config, best_ckpt_dir,
                             res_phrase["best_wer"])

    print("\n" + "=" * 65)
    print("Run de production terminé.")
    print(f"Checkpoint final : {best_ckpt_dir}")
    print(f"Prêt pour : python src/evaluate_on_test.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
