#!/usr/bin/env python3
"""
build_large_corpus.py — Étape 3c : construction d'un grand corpus via Wikipedia FR.

Objectif : obtenir au moins 12 000 paires sténo → français dédupliquées.
Arrêt au plus tard après MAX_ARTICLES articles.

Réutilise exactement la même logique que l'étape 3b :
  - lexique augmenté (data/processed/lexicon_augmented.csv)
  - même normalisation (sentence_utils_v2 + conversion_utils)
  - même tokeniseur (tokenize_v2)
  - même filtre de qualité (is_valid_sentence_v2, 5-20 tokens)
  - même pré-filtre couverture (>= 0.90)
  - même conversion longest-match, unknown_count == 0 obligatoire

Usage :
    python src/build_large_corpus.py
    python src/build_large_corpus.py --max-articles 500 --target-pairs 5000
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sentence_utils_v2 import (
    split_sentences,
    tokenize_v2,
    is_valid_sentence_v2,
    normalize_nfc,
    normalize_apostrophes,
    _TOKEN_RE_V2,
)
from conversion_utils import normalize_fr_target, convert_sentence_to_steno

# ── Paramètres ────────────────────────────────────────────────────────────────

DEFAULT_MAX_ARTICLES  = 1_500
DEFAULT_TARGET_PAIRS  = 12_000
MIN_COVERAGE          = 0.90
MIN_TOKENS            = 5
MAX_TOKENS            = 20
CHECKPOINT_EVERY      = 100   # articles entre deux checkpoints

# ── Chemins ───────────────────────────────────────────────────────────────────

LEXICON_AUG   = ROOT / "data" / "processed" / "lexicon_augmented.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
INTERIM_DIR   = ROOT / "data" / "interim"
REPORTS_DIR   = ROOT / "reports"


# ── Construction du lookup et de l'ensemble de tokens connus ──────────────────


def build_lookup_and_known(path: Path) -> tuple[dict, set]:
    """
    Construit :
      lookup_dict  : tuple(tokens) → steno_canonical
      known_tokens : ensemble de tous les tokens individuels du lexique
                     (utile pour le pré-filtre couverture)
    """
    lookup_dict:  dict[tuple, str] = {}
    known_tokens: set[str]         = set()

    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            entry = row["fr_entry_normalized"].strip()
            steno = row["steno_canonical"].strip()
            if not entry or not steno:
                continue
            tokens = tuple(entry.split())
            if tokens not in lookup_dict:
                lookup_dict[tokens] = steno
            # Contribue chaque token individuel à l'ensemble connu
            for tok in tokens:
                known_tokens.add(tok)

    return lookup_dict, known_tokens


# ── Pré-filtre couverture lexicale ────────────────────────────────────────────


def compute_coverage(tokens: list[str], known: set[str]) -> float:
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if t in known) / len(tokens)


# ── Filtres complémentaires ───────────────────────────────────────────────────


def is_clean_sentence(sentence: str) -> bool:
    return "\n" not in sentence and "|" not in sentence \
           and "--" not in sentence and "_" not in sentence


# ── Écriture CSV ──────────────────────────────────────────────────────────────


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── Boucle principale ─────────────────────────────────────────────────────────


def run(max_articles: int, target_pairs: int) -> dict:
    """
    Streame Wikipedia FR et construit les paires.
    Retourne les statistiques globales.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERREUR : installez le package datasets → pip install datasets")
        sys.exit(1)

    print("[A] Chargement du lexique augmenté…")
    lookup_dict, known_tokens = build_lookup_and_known(LEXICON_AUG)
    print(f"    {len(lookup_dict):,} entrées dans le lookup")
    print(f"    {len(known_tokens):,} tokens connus pour le pré-filtre")

    print("[B] Chargement de Wikipedia FR en streaming…")
    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.fr",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    # Structures d'accumulation
    candidate_rows:  list[dict] = []
    rejected_rows:   list[dict] = []
    article_log:     list[dict] = []
    checkpoints:     list[dict] = []
    seen_pairs:      set[tuple] = set()   # (source_steno, target_fr_normalized)

    n_articles    = 0
    n_sent_total  = 0
    n_sent_seen   = 0   # après split_sentences sur texte brut

    # Compteurs globaux pour le rapport final
    g_prefiltered = 0
    g_converted   = 0
    g_unknown_rej = 0
    g_cov_rej     = 0
    g_len_rej     = 0

    print(f"    Objectif : {target_pairs:,} paires | max {max_articles:,} articles\n")

    for article in ds:
        if n_articles >= max_articles:
            print(f"\n  Limite d'articles atteinte ({max_articles:,}).")
            break
        if len(candidate_rows) >= target_pairs:
            print(f"\n  Objectif de paires atteint ({target_pairs:,}).")
            break

        article_id    = article.get("id", "")
        article_title = article.get("title", "")
        text          = article.get("text", "")
        if not text:
            n_articles += 1
            continue

        # ── Segmentation ──────────────────────────────────────────────────────

        raw_sentences = split_sentences(text)
        n_sent_seen  += len(raw_sentences)

        art_prefiltered = 0
        art_converted   = 0
        art_rejected    = 0

        for sent_raw in raw_sentences:
            n_sent_total += 1

            # Normalisation de base (NFC + apostrophes)
            sent_nfc = normalize_apostrophes(normalize_nfc(sent_raw)).strip()
            if not sent_nfc:
                art_rejected += 1
                continue

            # Filtre qualité v2 (longueur 5-20, noise signals…)
            tokens_raw = tokenize_v2(sent_nfc)
            if not is_valid_sentence_v2(
                sent_nfc, tokens_raw,
                min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS,
            ):
                art_rejected += 1
                g_len_rej += 1
                continue

            # Filtre structure supplémentaire
            if not is_clean_sentence(sent_nfc):
                art_rejected += 1
                continue

            # Pré-filtre couverture
            cov = compute_coverage(tokens_raw, known_tokens)
            if cov < MIN_COVERAGE:
                art_rejected += 1
                g_cov_rej += 1
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sent_raw,
                    "sentence_normalized": "",
                    "reject_reason":      f"low_coverage ({cov:.3f})",
                })
                continue

            art_prefiltered += 1
            g_prefiltered   += 1

            # Normalisation cible
            target_fr_norm = normalize_fr_target(sent_nfc)
            if not target_fr_norm:
                art_rejected += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sent_raw, "sentence_normalized": target_fr_norm,
                    "reject_reason": "empty_after_normalization",
                })
                continue

            # Retokenisation sur la cible normalisée
            tokens = tokenize_v2(target_fr_norm)
            if len(tokens) < MIN_TOKENS or len(tokens) > MAX_TOKENS:
                art_rejected += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sent_raw, "sentence_normalized": target_fr_norm,
                    "reject_reason": f"len_after_norm ({len(tokens)})",
                })
                continue

            # Conversion sténo
            steno_units, unknown_count = convert_sentence_to_steno(
                tokens, lookup_dict
            )

            if unknown_count > 0:
                art_rejected += 1
                g_unknown_rej += 1
                unk = [re.match(r"<UNK:(.+)>", u).group(1)
                       for u in steno_units if re.match(r"<UNK:(.+)>", u)]
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sent_raw, "sentence_normalized": target_fr_norm,
                    "reject_reason": f"unresolved_token ({', '.join(unk[:3])})",
                })
                continue

            # Paire valide
            source_steno = " ".join(steno_units)
            pair_key = (source_steno, target_fr_norm)

            if pair_key in seen_pairs:
                art_rejected += 1
                continue
            seen_pairs.add(pair_key)

            art_converted   += 1
            g_converted     += 1

            candidate_rows.append({
                "pair_id":              g_converted,
                "article_id":          article_id,
                "article_title":       article_title,
                "target_fr_raw":       sent_raw,
                "target_fr_normalized": target_fr_norm,
                "source_steno":        source_steno,
                "num_fr_tokens":       len(tokens),
                "num_steno_units":     len(steno_units),
                "conversion_mode":     "longest_match_augmented",
            })

        # Journal par article
        article_log.append({
            "article_id":            article_id,
            "article_title":         article_title,
            "n_sentences_seen":      len(raw_sentences),
            "n_sentences_prefiltered": art_prefiltered,
            "n_sentences_converted": art_converted,
            "n_sentences_rejected":  art_rejected,
        })

        n_articles += 1

        # Checkpoint tous les CHECKPOINT_EVERY articles
        if n_articles % CHECKPOINT_EVERY == 0:
            n_dedup = len(candidate_rows)
            checkpoints.append({
                "articles_processed":      n_articles,
                "converted_before_dedup":  g_converted,
                "converted_after_dedup":   n_dedup,
            })
            print(
                f"  Art. {n_articles:>5} | phrases vues {n_sent_total:>8,} | "
                f"paires {n_dedup:>6,} | objectif {target_pairs:,}",
                flush=True,
            )

    # Checkpoint final
    checkpoints.append({
        "articles_processed":     n_articles,
        "converted_before_dedup": g_converted,
        "converted_after_dedup":  len(candidate_rows),
    })

    return {
        "candidate_rows":  candidate_rows,
        "rejected_rows":   rejected_rows,
        "article_log":     article_log,
        "checkpoints":     checkpoints,
        "n_articles":      n_articles,
        "n_sent_seen":     n_sent_seen,
        "n_sent_total":    n_sent_total,
        "g_prefiltered":   g_prefiltered,
        "g_converted":     g_converted,
        "g_cov_rej":       g_cov_rej,
        "g_len_rej":       g_len_rej,
        "g_unknown_rej":   g_unknown_rej,
        "target_pairs":    target_pairs,
        "max_articles":    max_articles,
    }


# ── Rapport et sorties ────────────────────────────────────────────────────────


def write_outputs(stats: dict) -> None:
    print("\n[C] Écriture des fichiers de sortie…")
    candidate_rows = stats["candidate_rows"]
    rejected_rows  = stats["rejected_rows"]
    n_final        = len(candidate_rows)

    PAIR_FIELDS = [
        "pair_id", "article_id", "article_title", "target_fr_raw",
        "target_fr_normalized", "source_steno", "num_fr_tokens",
        "num_steno_units", "conversion_mode",
    ]
    REJ_FIELDS = [
        "article_id", "article_title", "sentence_raw",
        "sentence_normalized", "reject_reason",
    ]

    # ── Fichiers données ──────────────────────────────────────────────────────

    full_path = PROCESSED_DIR / "corpus_pairs_full.csv"
    dedup_path = PROCESSED_DIR / "corpus_pairs_full_dedup.csv"

    # corpus_pairs_full.csv = corpus_pairs_full_dedup.csv dans notre cas
    # (déduplication faite en temps réel via seen_pairs)
    write_csv(full_path,  candidate_rows, PAIR_FIELDS)
    write_csv(dedup_path, candidate_rows, PAIR_FIELDS)

    write_csv(
        PROCESSED_DIR / "corpus_pairs_full_rejected.csv",
        rejected_rows, REJ_FIELDS,
    )
    write_csv(
        INTERIM_DIR / "article_processing_log.csv",
        stats["article_log"],
        ["article_id", "article_title", "n_sentences_seen",
         "n_sentences_prefiltered", "n_sentences_converted", "n_sentences_rejected"],
    )
    write_csv(
        INTERIM_DIR / "corpus_growth_checkpoints.csv",
        stats["checkpoints"],
        ["articles_processed", "converted_before_dedup", "converted_after_dedup"],
    )

    # ── Rapport growth by articles (checkpoints) ──────────────────────────────

    write_csv(
        REPORTS_DIR / "corpus_growth_by_articles.csv",
        stats["checkpoints"],
        ["articles_processed", "converted_before_dedup", "converted_after_dedup"],
    )

    print(f"    corpus_pairs_full_dedup.csv : {n_final:,} paires → {dedup_path}")

    # ── Samples ───────────────────────────────────────────────────────────────

    write_csv(
        REPORTS_DIR / "corpus_pairs_full_samples.csv",
        candidate_rows[:20],
        PAIR_FIELDS,
    )

    # ── Stats JSON ────────────────────────────────────────────────────────────

    avg_fr = avg_st = 0.0
    if candidate_rows:
        avg_fr = sum(r["num_fr_tokens"]   for r in candidate_rows) / n_final
        avg_st = sum(r["num_steno_units"] for r in candidate_rows) / n_final

    corpus_stats = {
        "version":                    "3c",
        "n_articles_processed":       stats["n_articles"],
        "n_sentences_extracted":      stats["n_sent_seen"],
        "n_sentences_prefiltered":    stats["g_prefiltered"],
        "n_converted_before_dedup":   stats["g_converted"],
        "n_pairs_final":              n_final,
        "target_pairs":               stats["target_pairs"],
        "target_reached":             n_final >= stats["target_pairs"],
        "rejection_breakdown": {
            "low_coverage":           stats["g_cov_rej"],
            "too_short_or_long":      stats["g_len_rej"],
            "unresolved_token":       stats["g_unknown_rej"],
        },
        "corpus_quality": {
            "avg_fr_tokens":          round(avg_fr, 2),
            "avg_steno_units":        round(avg_st, 2),
        },
    }

    json_path = REPORTS_DIR / "corpus_growth_stats.json"
    json_path.write_text(
        json.dumps(corpus_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── Rapport MD ────────────────────────────────────────────────────────────

    target_reached = n_final >= stats["target_pairs"]
    if target_reached:
        verdict = (
            f"**Objectif atteint** : {n_final:,} paires ≥ {stats['target_pairs']:,}. "
            "Prêt pour l'étape 4 (split train/valid/test)."
        )
    else:
        verdict = (
            f"**Objectif non atteint** : {n_final:,} paires après {stats['n_articles']:,} articles. "
            "Pour augmenter le volume : (a) augmenter MAX_ARTICLES, "
            "(b) assouplir le seuil de couverture, ou (c) compléter le lexique."
        )

    # Tableau checkpoint
    ckpt_lines = "\n".join(
        f"| {r['articles_processed']:,} | {r['converted_before_dedup']:,} "
        f"| {r['converted_after_dedup']:,} |"
        for r in stats["checkpoints"]
    )

    # Top articles les plus productifs
    top_articles = sorted(
        stats["article_log"],
        key=lambda r: -r["n_sentences_converted"],
    )[:10]
    top_art_lines = "\n".join(
        f"| {r['article_title'][:50]} | {r['n_sentences_seen']:,} "
        f"| {r['n_sentences_converted']:,} |"
        for r in top_articles
    )

    ex_lines = "\n".join(
        f"  - **FR** : {r['target_fr_normalized']}\n"
        f"    **Sténo** : `{r['source_steno']}`"
        for r in candidate_rows[:10]
    ) or "  _(aucune paire)_"

    md = (
        "# Rapport de croissance du corpus — Étape 3c\n\n"
        "## 1. Vue d'ensemble\n\n"
        "| Indicateur | Valeur |\n|---|---|\n"
        f"| Articles Wikipedia parcourus | {stats['n_articles']:,} |\n"
        f"| Phrases extraites (split) | {stats['n_sent_seen']:,} |\n"
        f"| Phrases préfiltrées (cov ≥ {MIN_COVERAGE}, {MIN_TOKENS}-{MAX_TOKENS} tokens) | {stats['g_prefiltered']:,} |\n"
        f"| Conversions réussies | {stats['g_converted']:,} |\n"
        f"| Paires finales (dédupliquées) | **{n_final:,}** |\n"
        f"| Objectif | {stats['target_pairs']:,} |\n\n"
        "## 2. Raisons de rejet\n\n"
        "| Raison | Nombre |\n|---|---|\n"
        f"| Couverture < {MIN_COVERAGE} | {stats['g_cov_rej']:,} |\n"
        f"| Longueur hors plage ({MIN_TOKENS}-{MAX_TOKENS}) | {stats['g_len_rej']:,} |\n"
        f"| Token(s) non résolu(s) | {stats['g_unknown_rej']:,} |\n\n"
        "## 3. Qualité des paires\n\n"
        "| Indicateur | Valeur |\n|---|---|\n"
        f"| Longueur moyenne FR (tokens) | {avg_fr:.2f} |\n"
        f"| Longueur moyenne sténo (unités) | {avg_st:.2f} |\n\n"
        "## 4. Croissance du corpus (checkpoints)\n\n"
        "| Articles | Converties (brut) | Paires (dédup) |\n|---|---|---|\n"
        f"{ckpt_lines}\n\n"
        "## 5. Top 10 articles les plus productifs\n\n"
        "| Article | Phrases vues | Paires converties |\n|---|---|---|\n"
        f"{top_art_lines}\n\n"
        "## 6. Exemples de paires\n\n"
        f"{ex_lines}\n\n"
        "## 7. Conclusion\n\n"
        f"{verdict}\n"
    )

    (REPORTS_DIR / "corpus_growth_report.md").write_text(md, encoding="utf-8")
    print(f"    corpus_growth_report.md → {REPORTS_DIR / 'corpus_growth_report.md'}")
    print(f"    corpus_growth_stats.json → {json_path}")


# ── Tests de cohérence ────────────────────────────────────────────────────────


def run_integrity_checks(candidate_rows: list[dict]) -> None:
    print("\n[D] Tests de cohérence…")
    errors = []
    seen = set()
    for r in candidate_rows:
        if not r["source_steno"]:
            errors.append(f"source_steno vide (pair_id={r['pair_id']})")
        if not r["target_fr_normalized"]:
            errors.append(f"target_fr_normalized vide (pair_id={r['pair_id']})")
        if r["num_fr_tokens"] < MIN_TOKENS:
            errors.append(f"trop court : {r['num_fr_tokens']} tokens (pair_id={r['pair_id']})")
        key = (r["source_steno"], r["target_fr_normalized"])
        if key in seen:
            errors.append(f"doublon détecté (pair_id={r['pair_id']})")
        seen.add(key)

    if errors:
        print(f"  [ERREUR] {len(errors)} problèmes :")
        for e in errors[:10]:
            print(f"    - {e}")
    else:
        print(f"  OK — {len(candidate_rows):,} paires passent tous les tests.")

    print(f"\n  10 exemples de paires finales :")
    for r in candidate_rows[:10]:
        print(f"    FR    : {r['target_fr_normalized']}")
        print(f"    Sténo : {r['source_steno']}")
        print()


# ── Point d'entrée ────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Étape 3c : grand corpus Wikipedia")
    p.add_argument("--max-articles", type=int, default=DEFAULT_MAX_ARTICLES,
                   help=f"Nombre maximum d'articles (défaut: {DEFAULT_MAX_ARTICLES})")
    p.add_argument("--target-pairs", type=int, default=DEFAULT_TARGET_PAIRS,
                   help=f"Objectif de paires dédupliquées (défaut: {DEFAULT_TARGET_PAIRS})")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 65)
    print("Étape 3c : construction du grand corpus Wikipedia")
    print("=" * 65)

    if not LEXICON_AUG.exists():
        print(f"[ERREUR] Fichier introuvable : {LEXICON_AUG}")
        sys.exit(1)

    stats = run(max_articles=args.max_articles, target_pairs=args.target_pairs)
    write_outputs(stats)
    run_integrity_checks(stats["candidate_rows"])

    n_final = len(stats["candidate_rows"])
    print("=" * 65)
    print(f"Paires finales : {n_final:,} / {args.target_pairs:,}")
    if n_final >= args.target_pairs:
        print("Objectif atteint. On peut passer à l'étape 4.")
    else:
        print(f"Objectif non atteint après {stats['n_articles']:,} articles.")
        print("Relancer avec --max-articles plus grand ou vérifier le lexique.")
    print("=" * 65)


if __name__ == "__main__":
    main()
