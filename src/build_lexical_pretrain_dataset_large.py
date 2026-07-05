#!/usr/bin/env python3
"""
build_lexical_pretrain_dataset_large.py — Dataset lexical avec modes de taille.

Lit lexicon_augmented.csv et produit un dataset seq2seq (steno → français)
avec split stratifié reproductible et taille configurable.

Usage :
    python src/build_lexical_pretrain_dataset_large.py                    # large (défaut)
    python src/build_lexical_pretrain_dataset_large.py --lexical_mode small
    python src/build_lexical_pretrain_dataset_large.py --lexical_mode large
    python src/build_lexical_pretrain_dataset_large.py --lexical_mode full

Modes :
    small  : 12 000 train /  2 000 valid  (MPS rapide)
    medium : 25 000 train /  3 000 valid  (MPS modéré)
    large  : 50 000 train /  5 000 valid  (MPS overnight — défaut)
    full   : tout le dataset (CUDA recommandé)
"""

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

LEX_PATH    = ROOT / "data" / "processed" / "lexicon_augmented.csv"
OUT_DIR     = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
VALID_RATIO  = 0.10

SIZE_CONFIGS = {
    "small":  {"train": 12_000, "valid":  2_000, "label": "small  (12k/2k)"},
    "medium": {"train": 25_000, "valid":  3_000, "label": "medium (25k/3k)"},
    "large":  {"train": 50_000, "valid":  5_000, "label": "large  (50k/5k)"},
    "full":   {"train": None,   "valid":  None,  "label": "full   (tout le dataset)"},
}


# ── Normalisation ─────────────────────────────────────────────────────────────


def normalize_target(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\u2019", "'")
    return " ".join(text.strip().split())


def assign_bin(n: int) -> str:
    if n == 1:
        return "1"
    if n == 2:
        return "2"
    return "3+"


# ── Chargement ────────────────────────────────────────────────────────────────


def load_all_pairs() -> list[dict]:
    rows = []
    seen = set()
    n_dup = 0
    n_empty = 0

    with open(LEX_PATH, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            src = row.get("steno_canonical", "").strip()
            tgt = normalize_target(row.get("fr_entry_normalized", ""))
            n_tok = int(row.get("fr_token_count", "1"))

            if not src or not tgt:
                n_empty += 1
                continue

            key = (src, tgt)
            if key in seen:
                n_dup += 1
                continue
            seen.add(key)

            rows.append({
                "source_text":        src,
                "target_text":        tgt,
                "source_token_count": len(src.split()),
                "target_token_count": n_tok,
                "pair_type":          "multi_word" if n_tok > 1 else "single_word",
                "length_bin":         assign_bin(n_tok),
            })

    print(f"  Paires lues    : {len(rows) + n_dup + n_empty:,}")
    print(f"  Vides ignorées : {n_empty}")
    print(f"  Doublons exclus: {n_dup}")
    print(f"  Paires uniques : {len(rows):,}")
    return rows


# ── Sous-échantillonnage stratifié ────────────────────────────────────────────


def sample_stratified(rows: list[dict], n_train: int | None,
                      n_valid: int | None) -> tuple[list[dict], list[dict]]:
    """
    Si n_train/n_valid sont None (mode full), utilise tout le dataset.
    Sinon, stratified sample de n_train + n_valid parmi les paires.
    """
    from sklearn.model_selection import train_test_split

    strata = [r["length_bin"] for r in rows]

    if n_train is None:
        # Mode full : split 90/10 sur tout
        train_rows, valid_rows = train_test_split(
            rows, test_size=VALID_RATIO, random_state=RANDOM_STATE,
            stratify=strata, shuffle=True,
        )
    else:
        total = n_train + n_valid
        if total > len(rows):
            print(f"  [INFO] Taille demandée ({total:,}) > disponible ({len(rows):,}). "
                  f"Utilisation de tout le dataset.")
            train_rows, valid_rows = train_test_split(
                rows, test_size=VALID_RATIO, random_state=RANDOM_STATE,
                stratify=strata, shuffle=True,
            )
        else:
            # Extraire un sous-ensemble stratifié puis resplitter
            frac = total / len(rows)
            sub_rows, _ = train_test_split(
                rows, train_size=frac, random_state=RANDOM_STATE,
                stratify=strata, shuffle=True,
            )
            sub_strata = [r["length_bin"] for r in sub_rows]
            v_frac = n_valid / total
            train_rows, valid_rows = train_test_split(
                sub_rows, test_size=v_frac, random_state=RANDOM_STATE,
                stratify=sub_strata, shuffle=True,
            )

    return list(train_rows), list(valid_rows)


# ── I/O ───────────────────────────────────────────────────────────────────────


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── Rapports ─────────────────────────────────────────────────────────────────


def write_reports(mode: str, all_rows, train_rows, valid_rows,
                  suffix: str) -> None:
    from collections import Counter

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    n_train = len(train_rows)
    n_valid = len(valid_rows)
    n_total = n_train + n_valid

    type_count = Counter(r["pair_type"] for r in all_rows)
    bin_count  = Counter(r["length_bin"] for r in all_rows)
    bin_train  = Counter(r["length_bin"] for r in train_rows)
    bin_valid  = Counter(r["length_bin"] for r in valid_rows)

    stats = {
        "mode":           mode,
        "suffix":         suffix,
        "total_available": len(all_rows),
        "total_sampled":  n_total,
        "train_size":     n_train,
        "valid_size":     n_valid,
        "valid_ratio":    round(n_valid / n_total, 3),
        "random_state":   RANDOM_STATE,
        "pair_type_counts": dict(type_count),
        "length_bin_train": dict(bin_train),
        "length_bin_valid": dict(bin_valid),
    }
    (REPORTS_DIR / f"lexical_dataset_stats{suffix}.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    bin_lines = "\n".join(
        f"| {b} | {bin_count.get(b,0):,} | {bin_train.get(b,0):,} | {bin_valid.get(b,0):,} |"
        for b in ["1", "2", "3+"]
    )
    examples = []
    for pt in ("single_word", "multi_word"):
        for r in [r for r in train_rows if r["pair_type"] == pt][:3]:
            examples.append(f"  - **Sténo** : `{r['source_text']}`  →  **FR** : {r['target_text']}")

    md = (
        f"# Rapport dataset lexical — mode {mode}\n\n"
        "## 1. Vue d'ensemble\n\n"
        "| Indicateur | Valeur |\n|---|---|\n"
        f"| Mode | `{mode}` |\n"
        f"| Paires disponibles | {len(all_rows):,} |\n"
        f"| Paires utilisées (train+valid) | {n_total:,} |\n"
        f"| Train lexical | **{n_train:,}** |\n"
        f"| Valid lexical | {n_valid:,} |\n"
        f"| Stratification | par longueur cible (1/2/3+) |\n"
        f"| random_state | {RANDOM_STATE} |\n\n"
        "## 2. Distribution par longueur cible\n\n"
        "| Bin | Total dispo | Train | Valid |\n|---|---|---|---|\n"
        f"{bin_lines}\n\n"
        "## 3. Exemples\n\n"
        "\n".join(examples) + "\n\n"
        "## 4. Estimation de durée (ByT5-small, MPS)\n\n"
        f"*Basé sur ~2.4s/step, batch=8 effectif :*\n\n"
        f"| Stage | Steps | Durée estimée |\n|---|---|---|\n"
        f"| C1 lexical (5 ep max) | {n_train//8*5:,} | ~{n_train//8*5*2.4/3600:.1f}h |\n"
        f"| C2 phrase (8 ep) | {6001//8*8:,} | ~{6001//8*8*2.4/3600:.1f}h |\n"
    )
    (REPORTS_DIR / f"lexical_dataset_report{suffix}.md").write_text(md, encoding="utf-8")
    print(f"  lexical_dataset_report{suffix}.md  → ok")
    print(f"  lexical_dataset_stats{suffix}.json → ok")


# ── Point d'entrée ────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lexical_mode",
        choices=list(SIZE_CONFIGS.keys()),
        default="large",
        help="Taille du dataset lexical (défaut : large = 50k/5k)"
    )
    args = parser.parse_args()
    mode = args.lexical_mode
    cfg  = SIZE_CONFIGS[mode]

    suffix = f"_{mode}" if mode != "small" else "_large"

    print("=" * 60)
    print(f"Dataset lexical — mode {cfg['label']}")
    print("=" * 60)

    if not LEX_PATH.exists():
        print(f"[ERREUR] Introuvable : {LEX_PATH}")
        sys.exit(1)

    print("[1] Chargement…")
    all_rows = load_all_pairs()

    print(f"[2] Sous-échantillonnage stratifié (mode={mode})…")
    train_rows, valid_rows = sample_stratified(
        all_rows, cfg["train"], cfg["valid"]
    )
    print(f"  Train : {len(train_rows):,}")
    print(f"  Valid : {len(valid_rows):,}")

    # Vérifications
    train_set = {(r["source_text"], r["target_text"]) for r in train_rows}
    valid_set = {(r["source_text"], r["target_text"]) for r in valid_rows}
    overlap   = train_set & valid_set
    assert not overlap, f"{len(overlap)} chevauchements!"
    assert all(r["source_text"] and r["target_text"] for r in train_rows + valid_rows)
    print("  [OK] Zéro chevauchement, aucune entrée vide.")

    print("[3] Écriture…")
    fields_all   = ["source_text", "target_text", "source_token_count",
                    "target_token_count", "pair_type", "length_bin"]
    fields_split = ["source_text", "target_text"]

    write_csv(OUT_DIR / f"lexical_pretrain_pairs{suffix}.csv",  all_rows,   fields_all)
    train_seq = [{"source_text": r["source_text"], "target_text": r["target_text"]}
                 for r in train_rows]
    valid_seq = [{"source_text": r["source_text"], "target_text": r["target_text"]}
                 for r in valid_rows]
    write_csv(OUT_DIR / f"lexical_pretrain_train{suffix}.csv", train_seq, fields_split)
    write_csv(OUT_DIR / f"lexical_pretrain_valid{suffix}.csv", valid_seq, fields_split)
    print(f"  lexical_pretrain_train{suffix}.csv → {len(train_seq):,} lignes")
    print(f"  lexical_pretrain_valid{suffix}.csv → {len(valid_seq):,} lignes")

    print("[4] Rapports…")
    write_reports(mode, all_rows, train_rows, valid_rows, suffix)

    print("=" * 60)
    print(f"Dataset lexical '{mode}' prêt : {len(train_rows):,} train / {len(valid_rows):,} valid")
    print("=" * 60)


if __name__ == "__main__":
    main()
