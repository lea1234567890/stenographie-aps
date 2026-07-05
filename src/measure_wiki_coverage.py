#!/usr/bin/env python3
"""
measure_wiki_coverage.py — Mesure de couverture lexicale du lexique sténo train_valid
sur un échantillon Wikipedia FR.

Usage :
    python src/measure_wiki_coverage.py
    python src/measure_wiki_coverage.py --max-articles 200 --max-sentences 5000
    python src/measure_wiki_coverage.py --lexicon data/processed/lexicon_train_valid.csv
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sentence_utils import (
    normalize_nfc,
    split_sentences,
    tokenize,
    is_valid_sentence,
)

# ── Constantes ─────────────────────────────────────────────────────────────────

MAX_ARTICLES   = 200
MAX_SENTENCES  = 5_000
TOP_N_UNKNOWN  = 100
EXAMPLE_N      = 10
HIGH_COV_THRESHOLD = 0.95
LOW_COV_THRESHOLD  = 0.70

# ── Chargement du lexique ──────────────────────────────────────────────────────

def load_known_keys(lexicon_path: Path) -> set[str]:
    """
    Charge les fr_key du lexique train_valid.
    Retourne un ensemble de clés normalisées.
    """
    df = pd.read_csv(lexicon_path, usecols=["fr_key"], dtype=str)
    keys = set(df["fr_key"].dropna().str.strip())
    print(f"  Lexique chargé : {len(keys):,} fr_key uniques")
    return keys


def save_known_keys(keys: set[str], out_path: Path) -> None:
    """Sauvegarde les fr_key dans un fichier texte trié."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(keys)))
    print(f"  → {out_path}  ({len(keys):,} entrées)")


# ── Couverture d'une phrase ────────────────────────────────────────────────────

def compute_coverage(tokens: list[str], known: set[str]) -> dict:
    """Calcule les métriques de couverture pour une liste de tokens."""
    n = len(tokens)
    known_toks = [t for t in tokens if t in known]
    unknown_toks = [t for t in tokens if t not in known]
    ratio = len(known_toks) / n if n > 0 else 0.0
    return {
        "num_tokens": n,
        "known_tokens": len(known_toks),
        "unknown_tokens": len(unknown_toks),
        "coverage_ratio": round(ratio, 6),
        "unknown_token_list": " | ".join(unknown_toks),
    }


# ── Pipeline Wikipedia ─────────────────────────────────────────────────────────

def stream_wikipedia(max_articles: int, max_sentences: int,
                     known: set[str]) -> list[dict]:
    """
    Streame Wikipedia FR via Hugging Face datasets.
    Retourne une liste de dicts (une entrée par phrase retenue).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERREUR : le package 'datasets' n'est pas installé.", file=sys.stderr)
        print("  → pip install datasets", file=sys.stderr)
        sys.exit(1)

    print("\nChargement Wikipedia FR en streaming …")
    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.fr",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    records = []
    articles_seen = 0
    sentences_extracted = 0

    for article in ds:
        if articles_seen >= max_articles:
            break
        if len(records) >= max_sentences:
            break

        article_id    = article.get("id", "")
        article_title = article.get("title", "")
        text          = article.get("text", "")

        if not text:
            continue

        sentences = split_sentences(text)
        sentences_extracted += len(sentences)

        for sent_raw in sentences:
            if len(records) >= max_sentences:
                break

            sent_nfc = normalize_nfc(sent_raw).strip()
            tokens   = tokenize(sent_nfc)

            if not is_valid_sentence(sent_nfc, tokens):
                continue

            cov = compute_coverage(tokens, known)
            records.append({
                "article_id":    article_id,
                "article_title": article_title,
                "sentence_raw":  sent_raw,
                "sentence_nfc":  sent_nfc,
                **cov,
            })

        articles_seen += 1
        if articles_seen % 20 == 0:
            print(f"  Articles parcourus : {articles_seen:>4} | "
                  f"Phrases retenues : {len(records):>5}", flush=True)

    print(f"\n  Articles parcourus    : {articles_seen:,}")
    print(f"  Phrases extraites     : {sentences_extracted:,}")
    print(f"  Phrases retenues      : {len(records):,}")
    return records, articles_seen, sentences_extracted


# ── Statistiques globales ──────────────────────────────────────────────────────

def compute_global_stats(df: pd.DataFrame, articles_seen: int,
                          sentences_extracted: int,
                          known: set[str]) -> dict:
    total_tokens   = int(df["num_tokens"].sum())
    total_known    = int(df["known_tokens"].sum())
    total_unknown  = int(df["unknown_tokens"].sum())

    pct_known   = round(total_known   / total_tokens * 100, 2) if total_tokens else 0
    pct_unknown = round(total_unknown / total_tokens * 100, 2) if total_tokens else 0

    # Tokens uniques connus / inconnus dans le corpus
    all_unknown_raw = []
    all_known_set   = set()
    all_unknown_set = set()
    for _, row in df.iterrows():
        toks = tokenize(row["sentence_nfc"])
        for t in toks:
            if t in known:
                all_known_set.add(t)
            else:
                all_unknown_set.add(t)
                all_unknown_raw.append(t)

    # Distribution de couverture
    def pct_above(threshold):
        return round((df["coverage_ratio"] >= threshold).sum() / len(df) * 100, 2)

    return {
        "articles_parcourues":          articles_seen,
        "phrases_extraites":            sentences_extracted,
        "phrases_retenues":             len(df),
        "total_tokens":                 total_tokens,
        "pct_tokens_connus":            pct_known,
        "pct_tokens_inconnus":          pct_unknown,
        "tokens_uniques_connus":        len(all_known_set),
        "tokens_uniques_inconnus":      len(all_unknown_set),
        "phrases_couverture_100pct":    int((df["coverage_ratio"] == 1.0).sum()),
        "phrases_couverture_gte95pct":  int((df["coverage_ratio"] >= 0.95).sum()),
        "phrases_couverture_gte90pct":  int((df["coverage_ratio"] >= 0.90).sum()),
        "phrases_couverture_gte80pct":  int((df["coverage_ratio"] >= 0.80).sum()),
        "phrases_couverture_gte70pct":  int((df["coverage_ratio"] >= 0.70).sum()),
    }, Counter(all_unknown_raw)


# ── Rapport Markdown ──────────────────────────────────────────────────────────

def render_markdown(stats: dict, top_unknown: list[tuple]) -> str:
    n = stats["phrases_retenues"]
    lines = [
        "# Rapport de couverture lexicale — Wikipedia FR",
        "",
        "## Vue d'ensemble",
        "",
        f"| Métrique | Valeur |",
        f"|---|---|",
        f"| Articles parcourus | {stats['articles_parcourues']:,} |",
        f"| Phrases extraites (brut) | {stats['phrases_extraites']:,} |",
        f"| Phrases retenues (après filtres) | {stats['phrases_retenues']:,} |",
        f"| Total tokens | {stats['total_tokens']:,} |",
        f"| Tokens connus (%) | {stats['pct_tokens_connus']} % |",
        f"| Tokens inconnus (%) | {stats['pct_tokens_inconnus']} % |",
        f"| Tokens uniques connus | {stats['tokens_uniques_connus']:,} |",
        f"| Tokens uniques inconnus | {stats['tokens_uniques_inconnus']:,} |",
        "",
        "## Distribution de couverture par phrase",
        "",
        f"| Seuil | Phrases | % du total |",
        f"|---|---|---|",
        f"| Couverture = 100 % | {stats['phrases_couverture_100pct']:,} "
        f"| {stats['phrases_couverture_100pct']/n*100:.1f} % |",
        f"| Couverture ≥ 95 % | {stats['phrases_couverture_gte95pct']:,} "
        f"| {stats['phrases_couverture_gte95pct']/n*100:.1f} % |",
        f"| Couverture ≥ 90 % | {stats['phrases_couverture_gte90pct']:,} "
        f"| {stats['phrases_couverture_gte90pct']/n*100:.1f} % |",
        f"| Couverture ≥ 80 % | {stats['phrases_couverture_gte80pct']:,} "
        f"| {stats['phrases_couverture_gte80pct']/n*100:.1f} % |",
        f"| Couverture ≥ 70 % | {stats['phrases_couverture_gte70pct']:,} "
        f"| {stats['phrases_couverture_gte70pct']/n*100:.1f} % |",
        "",
        f"## Top {len(top_unknown)} mots inconnus les plus fréquents",
        "",
        "| Rang | Token | Occurrences |",
        "|---|---|---|",
    ]
    for i, (token, count) in enumerate(top_unknown, 1):
        lines.append(f"| {i} | {token} | {count} |")
    lines.append("")
    return "\n".join(lines)


# ── Affichage console ─────────────────────────────────────────────────────────

def print_stats(stats: dict) -> None:
    w = 55
    print(f"\n{'═'*w}")
    print(f"  RÉSULTATS — Couverture lexicale Wikipedia FR")
    print(f"{'═'*w}")
    print(f"  Articles parcourus          : {stats['articles_parcourues']:>8,}")
    print(f"  Phrases extraites (brut)    : {stats['phrases_extraites']:>8,}")
    print(f"  Phrases retenues            : {stats['phrases_retenues']:>8,}")
    print(f"  Total tokens                : {stats['total_tokens']:>8,}")
    print(f"{'─'*w}")
    print(f"  Tokens connus               : {stats['pct_tokens_connus']:>7.2f} %")
    print(f"  Tokens inconnus             : {stats['pct_tokens_inconnus']:>7.2f} %")
    print(f"  Tokens uniques connus       : {stats['tokens_uniques_connus']:>8,}")
    print(f"  Tokens uniques inconnus     : {stats['tokens_uniques_inconnus']:>8,}")
    print(f"{'─'*w}")
    n = stats["phrases_retenues"]
    def pline(label, key):
        v = stats[key]
        pct = v / n * 100 if n else 0
        print(f"  {label:<30}: {v:>6,}  ({pct:.1f} %)")
    pline("Phrases couverture = 100 %",   "phrases_couverture_100pct")
    pline("Phrases couverture ≥ 95 %",    "phrases_couverture_gte95pct")
    pline("Phrases couverture ≥ 90 %",    "phrases_couverture_gte90pct")
    pline("Phrases couverture ≥ 80 %",    "phrases_couverture_gte80pct")
    pline("Phrases couverture ≥ 70 %",    "phrases_couverture_gte70pct")
    print(f"{'═'*w}")


def print_examples(df: pd.DataFrame) -> None:
    high = df[df["coverage_ratio"] >= HIGH_COV_THRESHOLD].nlargest(EXAMPLE_N, "coverage_ratio")
    low  = df[df["coverage_ratio"] <  LOW_COV_THRESHOLD ].nsmallest(EXAMPLE_N, "coverage_ratio")

    print(f"\n{'─'*70}")
    print(f"  {EXAMPLE_N} phrases à FORTE couverture (≥ {HIGH_COV_THRESHOLD*100:.0f} %)")
    print(f"{'─'*70}")
    for _, r in high.iterrows():
        print(f"  [{r['coverage_ratio']*100:5.1f}%] {r['sentence_nfc'][:80]}")

    print(f"\n{'─'*70}")
    print(f"  {EXAMPLE_N} phrases à FAIBLE couverture (< {LOW_COV_THRESHOLD*100:.0f} %)")
    print(f"{'─'*70}")
    for _, r in low.iterrows():
        unk = r["unknown_token_list"][:60] if r["unknown_token_list"] else "—"
        print(f"  [{r['coverage_ratio']*100:5.1f}%] {r['sentence_nfc'][:60]}")
        print(f"           inconnus : {unk}")


# ── Tests intégrés ────────────────────────────────────────────────────────────

def run_tests(df: pd.DataFrame) -> bool:
    print(f"\n{'─'*55}")
    print("  TESTS")
    print(f"{'─'*55}")
    all_ok = True

    # Test 1 : coverage_ratio ∈ [0, 1]
    bad_ratio = (~df["coverage_ratio"].between(0.0, 1.0)).sum()
    status = "OK" if bad_ratio == 0 else f"ECHEC ({bad_ratio} hors [0,1])"
    print(f"  [1] coverage_ratio ∈ [0,1] .............. {status}")
    if bad_ratio:
        all_ok = False

    # Test 2 : known + unknown == num_tokens
    mismatch = (df["known_tokens"] + df["unknown_tokens"] != df["num_tokens"]).sum()
    status = "OK" if mismatch == 0 else f"ECHEC ({mismatch} lignes)"
    print(f"  [2] known + unknown = num_tokens ........ {status}")
    if mismatch:
        all_ok = False

    # Test 3 : toutes les phrases ont >= 5 tokens
    too_short = (df["num_tokens"] < 5).sum()
    status = "OK" if too_short == 0 else f"ECHEC ({too_short} phrases < 5 tokens)"
    print(f"  [3] num_tokens >= 5 ..................... {status}")
    if too_short:
        all_ok = False

    print(f"\n  Résultat global : {'TOUS OK' if all_ok else 'DES ERREURS ONT ÉTÉ DÉTECTÉES'}")
    return all_ok


# ── Entrée principale ─────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mesure de couverture lexicale sténo sur Wikipedia FR."
    )
    parser.add_argument(
        "--lexicon",
        default="data/processed/lexicon_train_valid.csv",
        help="Chemin vers le CSV du lexique train_valid (défaut: data/processed/lexicon_train_valid.csv)"
    )
    parser.add_argument(
        "--max-articles", type=int, default=MAX_ARTICLES,
        help=f"Nombre max d'articles Wikipedia à parcourir (défaut: {MAX_ARTICLES})"
    )
    parser.add_argument(
        "--max-sentences", type=int, default=MAX_SENTENCES,
        help=f"Nombre max de phrases retenues (défaut: {MAX_SENTENCES})"
    )
    parser.add_argument(
        "--out-interim", default="data/interim",
        help="Répertoire pour le CSV de phrases (défaut: data/interim)"
    )
    parser.add_argument(
        "--out-processed", default="data/processed",
        help="Répertoire pour les fr_key exportés (défaut: data/processed)"
    )
    parser.add_argument(
        "--reports-dir", default="reports",
        help="Répertoire des rapports (défaut: reports)"
    )
    args = parser.parse_args()

    interim_dir   = Path(args.out_interim)
    processed_dir = Path(args.out_processed)
    reports_dir   = Path(args.reports_dir)
    for d in [interim_dir, processed_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Chargement du lexique
    print(f"\n{'═'*55}")
    print("  ÉTAPE 2 — Couverture lexicale Wikipedia FR")
    print(f"{'═'*55}")
    print(f"\nChargement du lexique : {args.lexicon}")
    known = load_known_keys(Path(args.lexicon))

    # 2. Export des fr_key
    save_known_keys(known, processed_dir / "known_fr_keys_train_valid.txt")

    # 3. Streaming Wikipedia et calcul de couverture
    records, articles_seen, sentences_extracted = stream_wikipedia(
        max_articles=args.max_articles,
        max_sentences=args.max_sentences,
        known=known,
    )

    if not records:
        print("Aucune phrase retenue. Vérifiez votre connexion ou les paramètres.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(records)

    # 4. Sauvegarde CSV principal
    csv_path = interim_dir / "wiki_sentence_coverage.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\n  → {csv_path}")

    # 5. Statistiques globales
    stats, unknown_counter = compute_global_stats(
        df, articles_seen, sentences_extracted, known
    )
    print_stats(stats)

    # 6. Top mots inconnus
    top_unknown = unknown_counter.most_common(TOP_N_UNKNOWN)
    top_df = pd.DataFrame(top_unknown, columns=["token", "occurrences"])
    top_df.index += 1
    top_path = reports_dir / "wiki_top_unknown_tokens.csv"
    top_df.to_csv(top_path, encoding="utf-8")
    print(f"\n  → {top_path}")

    print(f"\n  Top 20 mots inconnus :")
    for token, count in top_unknown[:20]:
        print(f"    {token:<25} {count:>5}")

    # 7. Exemples haute / basse couverture
    high_df = df[df["coverage_ratio"] >= HIGH_COV_THRESHOLD].nlargest(50, "coverage_ratio")
    low_df  = df[df["coverage_ratio"] <  LOW_COV_THRESHOLD ].nsmallest(50, "coverage_ratio")

    high_path = reports_dir / "wiki_sentence_examples_high.csv"
    low_path  = reports_dir / "wiki_sentence_examples_low.csv"
    high_df.to_csv(high_path, index=False, encoding="utf-8")
    low_df.to_csv(low_path,   index=False, encoding="utf-8")
    print(f"  → {high_path}")
    print(f"  → {low_path}")

    # 8. Rapport Markdown
    md = render_markdown(stats, top_unknown)
    md_path = reports_dir / "wiki_coverage_report.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"  → {md_path}")

    # 9. JSON de stats
    json_path = reports_dir / "wiki_coverage_stats.json"
    json_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"  → {json_path}")

    # 10. Exemples console
    print_examples(df)

    # 11. Tests intégrés
    all_ok = run_tests(df)

    print(f"\n{'═'*55}")
    print(f"  Pipeline terminé. Tests : {'TOUS OK' if all_ok else 'ECHECS DÉTECTÉS'}")
    print(f"{'═'*55}\n")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
