#!/usr/bin/env python3
"""
build_lexical_pretrain_dataset.py — Étape 7a : construction du dataset lexical.

Lit lexicon_augmented.csv, produit un dataset seq2seq propre (steno → français)
avec split train/valid stratifié reproductible.

Usage :
    python src/build_lexical_pretrain_dataset.py
"""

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
VALID_RATIO  = 0.10   # 10 % pour le valid lexical


# ── Normalisation ─────────────────────────────────────────────────────────────


def normalize_target(text: str) -> str:
    """NFC + strip + espaces intérieurs normalisés."""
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


def load_pairs() -> list[dict]:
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

            pair_type = "multi_word" if n_tok > 1 else "single_word"
            rows.append({
                "source_text":       src,
                "target_text":       tgt,
                "source_token_count": len(src.split()),
                "target_token_count": n_tok,
                "pair_type":          pair_type,
                "length_bin":         assign_bin(n_tok),
            })

    print(f"  Paires lues    : {len(rows) + n_dup + n_empty:,}")
    print(f"  Vides ignorées : {n_empty}")
    print(f"  Doublons exclus: {n_dup}")
    print(f"  Paires uniques : {len(rows):,}")
    return rows


# ── Split stratifié ──────────────────────────────────────────────────────────


def stratified_split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    from sklearn.model_selection import train_test_split

    strata = [r["length_bin"] for r in rows]
    train_rows, valid_rows = train_test_split(
        rows,
        test_size=VALID_RATIO,
        random_state=RANDOM_STATE,
        stratify=strata,
        shuffle=True,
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


def write_reports(all_rows, train_rows, valid_rows) -> None:
    from collections import Counter

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Distribution par type
    type_count = Counter(r["pair_type"] for r in all_rows)
    bin_count  = Counter(r["length_bin"] for r in all_rows)
    bin_train  = Counter(r["length_bin"] for r in train_rows)
    bin_valid  = Counter(r["length_bin"] for r in valid_rows)

    stats = {
        "total_pairs":      len(all_rows),
        "train_size":       len(train_rows),
        "valid_size":       len(valid_rows),
        "valid_ratio":      VALID_RATIO,
        "random_state":     RANDOM_STATE,
        "pair_type_counts": dict(type_count),
        "length_bin_counts": dict(bin_count),
        "length_bin_train":  dict(bin_train),
        "length_bin_valid":  dict(bin_valid),
    }
    (REPORTS_DIR / "lexical_dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    bin_lines = "\n".join(
        f"| {b} | {bin_count[b]:,} | {bin_train[b]:,} | {bin_valid[b]:,} |"
        for b in ["1", "2", "3+"]
    )
    type_lines = "\n".join(
        f"| {t} | {n:,} | {n/len(all_rows)*100:.1f}% |"
        for t, n in type_count.most_common()
    )

    # Quelques exemples
    examples = []
    for pt in ("single_word", "multi_word"):
        ex = [r for r in all_rows if r["pair_type"] == pt][:4]
        for r in ex:
            examples.append(f"  - **Sténo** : `{r['source_text']}`  →  **FR** : {r['target_text']}")

    md = (
        "# Rapport du dataset lexical — Étape 7a\n\n"
        "## 1. Vue d'ensemble\n\n"
        f"| Indicateur | Valeur |\n|---|---|\n"
        f"| Source | `data/processed/lexicon_augmented.csv` |\n"
        f"| Paires totales (dédupliquées) | **{len(all_rows):,}** |\n"
        f"| Train lexical | {len(train_rows):,} ({(1-VALID_RATIO)*100:.0f}%) |\n"
        f"| Valid lexical | {len(valid_rows):,} ({VALID_RATIO*100:.0f}%) |\n"
        f"| Stratification | par longueur cible (1 / 2 / 3+ tokens) |\n"
        f"| random_state | {RANDOM_STATE} |\n\n"
        "## 2. Distribution par type de paire\n\n"
        "| Type | N | % |\n|---|---|---|\n"
        f"{type_lines}\n\n"
        "## 3. Distribution par longueur cible\n\n"
        "| Bin | Total | Train | Valid |\n|---|---|---|---|\n"
        f"{bin_lines}\n\n"
        "## 4. Exemples de paires\n\n"
        "\n".join(examples) + "\n\n"
        "## 5. Usage\n\n"
        "Le dataset lexical sert à préentraîner T5-small et ByT5-small avant\n"
        "le fine-tuning sur les phrases complètes (train_seq2seq.csv).\n\n"
        "- Préfixe utilisé : `transcribe steno to french: ` + source_text\n"
        "- Normalisation : NFC + espaces normalisés (cohérent avec le corpus phrase)\n"
    )
    (REPORTS_DIR / "lexical_dataset_report.md").write_text(md, encoding="utf-8")
    print(f"  lexical_dataset_report.md  → {REPORTS_DIR / 'lexical_dataset_report.md'}")
    print(f"  lexical_dataset_stats.json → {REPORTS_DIR / 'lexical_dataset_stats.json'}")


# ── Point d'entrée ───────────────────────────────────────────────────────────


def main() -> None:
    print("=" * 60)
    print("Construction du dataset lexical")
    print("=" * 60)

    if not LEX_PATH.exists():
        print(f"[ERREUR] Introuvable : {LEX_PATH}")
        sys.exit(1)

    print("[1] Chargement et nettoyage…")
    all_rows = load_pairs()

    print("[2] Split stratifié train/valid (90/10, seed=42)…")
    train_rows, valid_rows = stratified_split(all_rows)
    print(f"  Train : {len(train_rows):,} paires")
    print(f"  Valid : {len(valid_rows):,} paires")

    # Vérifications
    train_set = {(r["source_text"], r["target_text"]) for r in train_rows}
    valid_set = {(r["source_text"], r["target_text"]) for r in valid_rows}
    overlap = train_set & valid_set
    assert not overlap, f"{len(overlap)} chevauchements train/valid!"
    print("  [OK] Zéro chevauchement train/valid.")

    print("[3] Écriture des fichiers…")
    fields_all   = ["source_text", "target_text", "source_token_count",
                    "target_token_count", "pair_type", "length_bin"]
    fields_split = ["source_text", "target_text"]

    write_csv(OUT_DIR / "lexical_pretrain_pairs.csv",  all_rows,   fields_all)
    # Pour train/valid, on ne garde que source_text et target_text (format seq2seq)
    train_seq2seq = [{"source_text": r["source_text"], "target_text": r["target_text"]} for r in train_rows]
    valid_seq2seq = [{"source_text": r["source_text"], "target_text": r["target_text"]} for r in valid_rows]
    write_csv(OUT_DIR / "lexical_pretrain_train.csv",  train_seq2seq, fields_split)
    write_csv(OUT_DIR / "lexical_pretrain_valid.csv",  valid_seq2seq, fields_split)

    print(f"  lexical_pretrain_pairs.csv → {OUT_DIR / 'lexical_pretrain_pairs.csv'}")
    print(f"  lexical_pretrain_train.csv → {OUT_DIR / 'lexical_pretrain_train.csv'}")
    print(f"  lexical_pretrain_valid.csv → {OUT_DIR / 'lexical_pretrain_valid.csv'}")

    print("[4] Écriture des rapports…")
    write_reports(all_rows, train_rows, valid_rows)

    print("=" * 60)
    print(f"Dataset lexical prêt : {len(all_rows):,} paires")
    print("=" * 60)


if __name__ == "__main__":
    main()
