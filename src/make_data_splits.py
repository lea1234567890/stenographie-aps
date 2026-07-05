#!/usr/bin/env python3
"""
make_data_splits.py — Étape 4 : split train / validation / test.

Lit data/processed/corpus_pairs_full_dedup.csv et produit trois ensembles
disjoints, reproductibles et stratifiés par longueur de phrase.

Tailles cibles :
    test       = 5 000  (imposé par le sujet)
    validation = 1 000
    train      = reste  (≈ 6 001 avec 12 001 paires totales)

Stratification :
    bins de num_fr_tokens : 5-7 | 8-10 | 11-13 | 14-16 | 17-20

Stratégie de split :
    1. train_test_split(all, test_size=5000, stratify=bin, random_state=42)
       → test (5 000) + pool (7 001)
    2. train_test_split(pool, test_size=1000, stratify=bin, random_state=42)
       → valid (1 000) + train (6 001)

Usage :
    python src/make_data_splits.py
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

# ── Chemins ───────────────────────────────────────────────────────────────────

ROOT         = Path(__file__).resolve().parent.parent
CORPUS_PATH  = ROOT / "data" / "processed" / "corpus_pairs_full_dedup.csv"
SPLITS_DIR   = ROOT / "data" / "splits"
INTERIM_DIR  = ROOT / "data" / "interim"
REPORTS_DIR  = ROOT / "reports"

# ── Paramètres ────────────────────────────────────────────────────────────────

N_TEST       = 5_000
N_VALID      = 1_000
RANDOM_STATE = 42

PAIR_FIELDS = [
    "pair_id", "article_id", "article_title",
    "source_steno", "target_fr_raw", "target_fr_normalized",
    "num_fr_tokens", "num_steno_units", "split",
]
SEQ2SEQ_FIELDS = ["source_text", "target_text"]

# ── Bins de longueur ──────────────────────────────────────────────────────────

BINS = [
    ("5-7",   5,  7),
    ("8-10",  8,  10),
    ("11-13", 11, 13),
    ("14-16", 14, 16),
    ("17-20", 17, 20),
]


def assign_bin(n_tokens: int) -> str:
    for label, lo, hi in BINS:
        if lo <= n_tokens <= hi:
            return label
    return "other"


# ── I/O ───────────────────────────────────────────────────────────────────────


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_seq2seq(path: Path, rows: list[dict]) -> None:
    """Fichier seq2seq : source_text = source_steno, target_text = target_fr_normalized."""
    seq_rows = [
        {"source_text": r["source_steno"],
         "target_text": r["target_fr_normalized"]}
        for r in rows
    ]
    write_csv(path, seq_rows, SEQ2SEQ_FIELDS)


# ── Chargement et vérification ────────────────────────────────────────────────


def load_and_verify(path: Path) -> list[dict]:
    """Charge le corpus et effectue les vérifications préliminaires."""
    print(f"[1] Chargement de {path.name}…")
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    n = len(rows)
    print(f"    {n:,} lignes lues")

    # Doublons exacts sur (source_steno, target_fr_normalized)
    keys = [(r["source_steno"], r["target_fr_normalized"]) for r in rows]
    n_dup = n - len(set(keys))
    if n_dup:
        print(f"    [AVERTISSEMENT] {n_dup} doublons exacts détectés — retrait")
        seen: set[tuple] = set()
        deduped = []
        for r in rows:
            k = (r["source_steno"], r["target_fr_normalized"])
            if k not in seen:
                seen.add(k)
                deduped.append(r)
        rows = deduped
        print(f"    {len(rows):,} lignes après déduplication")
    else:
        print("    Aucun doublon détecté.")

    # Lignes vides
    n_empty_steno  = sum(1 for r in rows if not r["source_steno"].strip())
    n_empty_target = sum(1 for r in rows if not r["target_fr_normalized"].strip())
    if n_empty_steno or n_empty_target:
        print(f"    [AVERTISSEMENT] {n_empty_steno} source_steno vides, "
              f"{n_empty_target} target_fr_normalized vides — retrait")
        rows = [r for r in rows
                if r["source_steno"].strip() and r["target_fr_normalized"].strip()]

    print(f"    Corpus valide : {len(rows):,} paires")
    return rows


# ── Stratification et split ───────────────────────────────────────────────────


def make_splits(rows: list[dict]) -> tuple[list, list, list]:
    """
    Construit les trois ensembles disjoints et stratifiés.
    Retourne (train, valid, test).
    """
    n = len(rows)
    if n < N_TEST + N_VALID + 1:
        print(f"[ERREUR] Corpus trop petit ({n}) pour test={N_TEST} + valid={N_VALID}")
        sys.exit(1)

    # Bin de stratification pour chaque ligne
    bins = [assign_bin(int(r["num_fr_tokens"])) for r in rows]

    indices = list(range(n))

    # ── Étape 1 : isoler le test ──────────────────────────────────────────────
    pool_idx, test_idx = train_test_split(
        indices,
        test_size=N_TEST,
        stratify=[bins[i] for i in indices],
        random_state=RANDOM_STATE,
    )
    print(f"[2] Étape 1 — test isolé : {len(test_idx):,} | pool : {len(pool_idx):,}")

    # ── Étape 2 : isoler la validation depuis le pool ─────────────────────────
    train_idx, valid_idx = train_test_split(
        pool_idx,
        test_size=N_VALID,
        stratify=[bins[i] for i in pool_idx],
        random_state=RANDOM_STATE,
    )
    print(f"    Étape 2 — train : {len(train_idx):,} | valid : {len(valid_idx):,}")

    def pick(idx_list: list[int], split_name: str) -> list[dict]:
        result = []
        for i in idx_list:
            r = dict(rows[i])
            r["split"] = split_name
            r["len_bin"] = bins[i]
            result.append(r)
        return result

    return pick(train_idx, "train"), pick(valid_idx, "valid"), pick(test_idx, "test")


# ── Vérification croisée ──────────────────────────────────────────────────────


def check_no_overlap(train: list, valid: list, test: list) -> dict:
    """Vérifie l'absence de tout chevauchement entre les splits."""
    def key_set(rows: list) -> set:
        return {(r["source_steno"], r["target_fr_normalized"]) for r in rows}

    tr, va, te = key_set(train), key_set(valid), key_set(test)
    ov_tv = len(tr & va)
    ov_tt = len(tr & te)
    ov_vt = len(va & te)

    for name, n in [("train∩valid", ov_tv), ("train∩test", ov_tt), ("valid∩test", ov_vt)]:
        status = "OK" if n == 0 else f"[ERREUR] {n} chevauchements"
        print(f"    Overlap {name} : {status}")

    return {
        "duplicate_overlap_train_valid": ov_tv,
        "duplicate_overlap_train_test":  ov_tt,
        "duplicate_overlap_valid_test":  ov_vt,
    }


# ── Statistiques par split ────────────────────────────────────────────────────


def split_stats(rows: list[dict], name: str) -> dict:
    tokens  = [int(r["num_fr_tokens"])   for r in rows]
    steno   = [int(r["num_steno_units"]) for r in rows]
    bin_ctr = Counter(r["len_bin"] for r in rows)
    art_ctr = Counter(r["article_title"] for r in rows)
    return {
        "split":         name,
        "n":             len(rows),
        "avg_fr_tokens": round(sum(tokens) / len(tokens), 2) if tokens else 0,
        "avg_steno_units": round(sum(steno) / len(steno), 2) if steno else 0,
        "bin_distribution": dict(bin_ctr),
        "n_distinct_articles": len(art_ctr),
    }


# ── Écriture de toutes les sorties ────────────────────────────────────────────


def write_all(
    train: list, valid: list, test: list,
    corpus_n: int, overlaps: dict,
) -> None:
    print("\n[3] Écriture des fichiers…")

    # ── Splits complets ───────────────────────────────────────────────────────
    for rows, name in [(train, "train"), (valid, "valid"), (test, "test")]:
        write_csv(SPLITS_DIR / f"{name}_pairs.csv", rows, PAIR_FIELDS)
        write_seq2seq(SPLITS_DIR / f"{name}_seq2seq.csv", rows)

    # ── Diagnostics ───────────────────────────────────────────────────────────
    diag_rows = []
    for rows, name in [(train, "train"), (valid, "valid"), (test, "test")]:
        for r in rows:
            diag_rows.append({
                "pair_id":       r["pair_id"],
                "split":         name,
                "len_bin":       r["len_bin"],
                "num_fr_tokens": r["num_fr_tokens"],
                "article_title": r["article_title"],
            })
    write_csv(
        INTERIM_DIR / "split_diagnostics.csv",
        diag_rows,
        ["pair_id", "split", "len_bin", "num_fr_tokens", "article_title"],
    )

    # ── Distribution des longueurs ────────────────────────────────────────────
    len_dist_rows = []
    for bin_label, lo, hi in BINS:
        row = {"bin": bin_label}
        for split_rows, name in [(train, "train"), (valid, "valid"), (test, "test")]:
            n_bin = sum(1 for r in split_rows if r["len_bin"] == bin_label)
            n_tot = len(split_rows)
            row[f"{name}_n"]   = n_bin
            row[f"{name}_pct"] = round(n_bin / n_tot * 100, 1) if n_tot else 0
        len_dist_rows.append(row)

    write_csv(
        REPORTS_DIR / "split_length_distribution.csv",
        len_dist_rows,
        ["bin", "train_n", "train_pct", "valid_n", "valid_pct", "test_n", "test_pct"],
    )

    # ── Distribution des articles ─────────────────────────────────────────────
    all_titles = set(r["article_title"] for r in train + valid + test)
    art_rows = []
    for title in sorted(all_titles):
        art_rows.append({
            "article_title": title,
            "train_n": sum(1 for r in train if r["article_title"] == title),
            "valid_n": sum(1 for r in valid if r["article_title"] == title),
            "test_n":  sum(1 for r in test  if r["article_title"] == title),
        })
    write_csv(
        REPORTS_DIR / "split_article_distribution.csv",
        art_rows,
        ["article_title", "train_n", "valid_n", "test_n"],
    )

    # ── Samples (50 par split) ────────────────────────────────────────────────
    SAMPLE_FIELDS = ["pair_id", "article_title", "target_fr_normalized",
                     "source_steno", "num_fr_tokens", "split"]
    for rows, name in [(train, "train"), (valid, "valid"), (test, "test")]:
        write_csv(
            REPORTS_DIR / f"{name}_samples.csv",
            rows[:50],
            SAMPLE_FIELDS,
        )

    # ── Stats JSON ────────────────────────────────────────────────────────────
    st_tr  = split_stats(train, "train")
    st_va  = split_stats(valid, "valid")
    st_te  = split_stats(test,  "test")

    stats = {
        "n_total":              corpus_n,
        "n_train":              len(train),
        "n_valid":              len(valid),
        "n_test":               len(test),
        "random_seed":          RANDOM_STATE,
        "stratification_feature": "num_fr_tokens_bin",
        "bins":                 [b[0] for b in BINS],
        **overlaps,
        "quality": {
            "train": {k: v for k, v in st_tr.items() if k != "split"},
            "valid": {k: v for k, v in st_va.items() if k != "split"},
            "test":  {k: v for k, v in st_te.items() if k != "split"},
        },
    }
    (REPORTS_DIR / "split_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── Rapport MD ────────────────────────────────────────────────────────────
    def bin_table(split_rows: list[dict]) -> str:
        lines = []
        n = len(split_rows)
        for label, lo, hi in BINS:
            k = sum(1 for r in split_rows if r["len_bin"] == label)
            lines.append(f"| {label} | {k:,} | {k/n*100:.1f}% |")
        return "\n".join(lines)

    all_ok = all(v == 0 for v in overlaps.values())
    overlap_status = "Aucun chevauchement entre les splits." if all_ok \
        else f"[AVERTISSEMENT] Chevauchements détectés : {overlaps}"

    md = (
        "# Rapport de split — Étape 4\n\n"
        "## 1. Vue d'ensemble\n\n"
        "| Ensemble | Taille | % du corpus |\n|---|---|---|\n"
        f"| Train | {len(train):,} | {len(train)/corpus_n*100:.1f}% |\n"
        f"| Validation | {len(valid):,} | {len(valid)/corpus_n*100:.1f}% |\n"
        f"| Test | {len(test):,} | {len(test)/corpus_n*100:.1f}% |\n"
        f"| **Total** | **{corpus_n:,}** | 100% |\n\n"
        f"Confirmation test = {len(test):,} phrases (imposé = {N_TEST:,}) : "
        f"{'**OK**' if len(test) == N_TEST else '[ERREUR]'}\n\n"
        "## 2. Contrôle des doublons entre splits\n\n"
        f"{overlap_status}\n\n"
        "| Paire de splits | Doublons |\n|---|---|\n"
        f"| train ∩ valid | {overlaps['duplicate_overlap_train_valid']} |\n"
        f"| train ∩ test  | {overlaps['duplicate_overlap_train_test']} |\n"
        f"| valid ∩ test  | {overlaps['duplicate_overlap_valid_test']} |\n\n"
        "## 3. Distribution des longueurs\n\n"
        "### Train\n\n"
        "| Bin | N | % |\n|---|---|---|\n"
        f"{bin_table(train)}\n\n"
        "### Validation\n\n"
        "| Bin | N | % |\n|---|---|---|\n"
        f"{bin_table(valid)}\n\n"
        "### Test\n\n"
        "| Bin | N | % |\n|---|---|---|\n"
        f"{bin_table(test)}\n\n"
        "## 4. Articles distincts par split\n\n"
        f"| Split | Articles distincts |\n|---|---|\n"
        f"| Train | {st_tr['n_distinct_articles']:,} |\n"
        f"| Valid | {st_va['n_distinct_articles']:,} |\n"
        f"| Test  | {st_te['n_distinct_articles']:,} |\n\n"
        "## 5. Qualité des splits\n\n"
        "| Split | Longueur moy. FR | Longueur moy. sténo |\n|---|---|---|\n"
        f"| Train | {st_tr['avg_fr_tokens']} | {st_tr['avg_steno_units']} |\n"
        f"| Valid | {st_va['avg_fr_tokens']} | {st_va['avg_steno_units']} |\n"
        f"| Test  | {st_te['avg_fr_tokens']} | {st_te['avg_steno_units']} |\n\n"
        "## 6. Paramètres du split\n\n"
        f"- `random_state = {RANDOM_STATE}`\n"
        f"- Stratification : `num_fr_tokens_bin` ({', '.join(b[0] for b in BINS)})\n"
        f"- Méthode : `sklearn.model_selection.train_test_split` (deux passes)\n\n"
        "## 7. Conclusion\n\n"
        "Le split est reproductible, stratifié et sans aucun chevauchement.\n"
        "Les fichiers `*_seq2seq.csv` sont prêts pour l'entraînement.\n"
    )
    (REPORTS_DIR / "split_report.md").write_text(md, encoding="utf-8")

    print(f"    data/splits/          → train ({len(train):,}), "
          f"valid ({len(valid):,}), test ({len(test):,})")
    print(f"    reports/split_report.md")
    print(f"    reports/split_stats.json")


# ── Tests de cohérence ────────────────────────────────────────────────────────


def run_integrity_checks(train: list, valid: list, test: list) -> None:
    print("\n[4] Tests de cohérence…")
    errors = []

    # Tailles exactes
    if len(test) != N_TEST:
        errors.append(f"test : {len(test)} ≠ {N_TEST}")
    if len(valid) != N_VALID:
        errors.append(f"valid : {len(valid)} ≠ {N_VALID}")

    # Aucune ligne vide
    for rows, name in [(train, "train"), (valid, "valid"), (test, "test")]:
        for r in rows:
            if not r["source_steno"].strip():
                errors.append(f"source_steno vide dans {name} (pair_id={r['pair_id']})")
            if not r["target_fr_normalized"].strip():
                errors.append(f"target_fr_normalized vide dans {name}")

    if errors:
        print(f"  [ERREUR] {len(errors)} problèmes :")
        for e in errors[:10]:
            print(f"    - {e}")
    else:
        print(f"  OK — train={len(train):,}, valid={len(valid):,}, test={len(test):,}")
        print(f"  OK — aucune ligne vide")
        print(f"  OK — test contient exactement {N_TEST:,} paires")

    # 10 exemples par split
    for rows, name in [(train, "train"), (valid, "valid"), (test, "test")]:
        print(f"\n  10 exemples {name.upper()} :")
        for r in rows[:10]:
            print(f"    [{r['len_bin']}] {r['target_fr_normalized'][:60]}")
            print(f"          {r['source_steno'][:60]}")

    # Distribution longueur par split
    print("\n  Distribution des longueurs (bins) :")
    header = f"{'Bin':>8}  {'Train':>7}  {'Valid':>6}  {'Test':>6}"
    print(f"  {header}")
    for label, lo, hi in BINS:
        tr_n = sum(1 for r in train if r["len_bin"] == label)
        va_n = sum(1 for r in valid if r["len_bin"] == label)
        te_n = sum(1 for r in test  if r["len_bin"] == label)
        print(f"  {label:>8}  {tr_n:>7,}  {va_n:>6,}  {te_n:>6,}")


# ── Point d'entrée ────────────────────────────────────────────────────────────


def main() -> None:
    print("=" * 60)
    print("Étape 4 : split train / validation / test")
    print("=" * 60)

    if not CORPUS_PATH.exists():
        print(f"[ERREUR] Fichier introuvable : {CORPUS_PATH}")
        sys.exit(1)

    rows  = load_and_verify(CORPUS_PATH)
    train, valid, test = make_splits(rows)

    print("\n[2b] Contrôle des chevauchements…")
    overlaps = check_no_overlap(train, valid, test)

    write_all(train, valid, test, len(rows), overlaps)
    run_integrity_checks(train, valid, test)

    print("\n" + "=" * 60)
    print(f"Split terminé : train={len(train):,} | "
          f"valid={len(valid):,} | test={len(test):,}")
    print("Prêt pour l'étape 5 (entraînement du modèle).")
    print("=" * 60)


if __name__ == "__main__":
    main()
