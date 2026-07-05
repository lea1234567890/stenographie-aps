#!/usr/bin/env python3
"""
build_paired_corpus.py — Étape 3 : construction du corpus de paires sténo → français.

Usage :
    python src/build_paired_corpus.py

Entrées :
    data/processed/lexicon_train_valid.csv
    data/interim/wiki_sentence_coverage_v2.csv

Sorties :
    data/processed/lexicon_canonical.csv
    data/processed/corpus_pairs_candidate.csv
    data/processed/corpus_pairs_rejected.csv
    data/interim/conversion_debug_samples.csv
    reports/corpus_build_report.md
    reports/corpus_build_stats.json
    reports/corpus_pairs_samples.csv
    reports/unresolved_patterns.csv

Important :
    - Pas de split train/valid/test ici.
    - Pas d'entraînement de modèle.
    - Pas de calcul de WER.
    - But unique : construire un corpus candidat propre.
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sentence_utils_v2 import tokenize_v2
from conversion_utils import (
    normalize_fr_target,
    build_canonical_lexicon,
    convert_sentence_to_steno,
)

# ── Chemins ───────────────────────────────────────────────────────────────────

ROOT          = Path(__file__).resolve().parent.parent
LEXICON_PATH  = ROOT / "data" / "processed" / "lexicon_train_valid.csv"
WIKI_PATH     = ROOT / "data" / "interim" / "wiki_sentence_coverage_v2.csv"

PROCESSED_DIR = ROOT / "data" / "processed"
INTERIM_DIR   = ROOT / "data" / "interim"
REPORTS_DIR   = ROOT / "reports"

# ── Seuils ───────────────────────────────────────────────────────────────────

MIN_COVERAGE  = 0.90   # couverture lexicale minimale (issue de l'étape 2b)
MIN_TOKENS    = 5      # longueur minimale de la phrase (tokens)
MAX_TOKENS    = 20     # longueur maximale de la phrase (tokens)

# ── Helpers ───────────────────────────────────────────────────────────────────


def is_clean_sentence(sentence: str) -> bool:
    """Vérifie que la phrase est mono-ligne et ne contient pas de bruit structurel."""
    if "\n" in sentence:
        return False
    if "|" in sentence or "--" in sentence or "_" in sentence:
        return False
    return True


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── Étape A : lexique canonique ───────────────────────────────────────────────


def step_a_build_canonical_lexicon() -> dict:
    """Construit et sauvegarde le lexique canonique."""
    print("[A] Construction du lexique canonique…")
    lookup_dict, canonical_rows = build_canonical_lexicon(LEXICON_PATH)

    out_path = PROCESSED_DIR / "lexicon_canonical.csv"
    write_csv(
        out_path,
        canonical_rows,
        ["fr_entry_normalized", "fr_token_count", "steno_canonical",
         "n_variants", "total_frequency"],
    )
    print(f"    {len(canonical_rows):,} entrées canoniques → {out_path}")
    return lookup_dict


# ── Étape B : conversion des phrases Wikipedia ────────────────────────────────


def step_b_convert_sentences(lookup_dict: dict) -> dict:
    """
    Lit wiki_sentence_coverage_v2.csv, filtre, convertit, et produit les sorties.
    Retourne les statistiques de l'étape.
    """
    print("[B] Conversion des phrases Wikipedia…")

    candidate_rows: list[dict] = []
    rejected_rows:  list[dict] = []
    debug_rows:     list[dict] = []
    unresolved_counter: Counter = Counter()

    n_read      = 0
    n_prefilter = 0  # passent le préfiltrage
    n_empty     = 0  # vides après normalisation
    n_too_short = 0
    n_too_long  = 0
    n_noisy     = 0
    n_low_cov   = 0
    n_converted = 0
    n_unknown   = 0  # rejetées pour token inconnu

    with open(WIKI_PATH, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            n_read += 1

            article_id    = row["article_id"]
            article_title = row["article_title"]
            sentence_raw  = row["sentence_raw"]
            sentence_nfc  = row["sentence_nfc"]
            num_tokens    = int(row["num_tokens"])
            coverage_ratio = float(row["coverage_ratio"])

            # ── Préfiltrage ─────────────────────────────────────────────────

            # Couverture lexicale
            if coverage_ratio < MIN_COVERAGE:
                n_low_cov += 1
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sentence_raw,
                    "sentence_normalized": "",
                    "reject_reason":      f"low_coverage ({coverage_ratio:.3f})",
                })
                continue

            # Longueur
            if num_tokens < MIN_TOKENS:
                n_too_short += 1
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sentence_raw,
                    "sentence_normalized": "",
                    "reject_reason":      f"too_short ({num_tokens} tokens)",
                })
                continue
            if num_tokens > MAX_TOKENS:
                n_too_long += 1
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sentence_raw,
                    "sentence_normalized": "",
                    "reject_reason":      f"too_long ({num_tokens} tokens)",
                })
                continue

            # Bruit structurel
            if not is_clean_sentence(sentence_nfc):
                n_noisy += 1
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sentence_raw,
                    "sentence_normalized": "",
                    "reject_reason":      "noisy_structure",
                })
                continue

            n_prefilter += 1

            # ── Normalisation de la cible française ─────────────────────────

            target_fr_normalized = normalize_fr_target(sentence_nfc)
            if not target_fr_normalized:
                n_empty += 1
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sentence_raw,
                    "sentence_normalized": target_fr_normalized,
                    "reject_reason":      "empty_after_normalization",
                })
                continue

            # ── Tokenisation (même tokeniseur qu'étape 2b) ──────────────────

            tokens = tokenize_v2(target_fr_normalized)
            if len(tokens) < MIN_TOKENS:
                n_too_short += 1
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sentence_raw,
                    "sentence_normalized": target_fr_normalized,
                    "reject_reason":      f"too_short_after_norm ({len(tokens)} tokens)",
                })
                continue
            if len(tokens) > MAX_TOKENS:
                n_too_long += 1
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sentence_raw,
                    "sentence_normalized": target_fr_normalized,
                    "reject_reason":      f"too_long_after_norm ({len(tokens)} tokens)",
                })
                continue

            # ── Conversion en sténo (longest-match L→R) ─────────────────────

            steno_units, unknown_count = convert_sentence_to_steno(
                tokens, lookup_dict
            )

            # Enregistrement debug (tous les candidats convertis ou non)
            if len(debug_rows) < 500:
                debug_rows.append({
                    "article_id":          article_id,
                    "article_title":       article_title,
                    "sentence_raw":        sentence_raw,
                    "target_fr_normalized": target_fr_normalized,
                    "tokens":              " | ".join(tokens),
                    "steno_units":         " ".join(steno_units),
                    "unknown_count":       unknown_count,
                    "conversion_ok":       unknown_count == 0,
                })

            # Collecte des tokens inconnus pour rapport
            for unit in steno_units:
                m = re.match(r"<UNK:(.+)>", unit)
                if m:
                    unresolved_counter[m.group(1)] += 1

            # ── Décision : garder ou rejeter ─────────────────────────────────

            if unknown_count > 0:
                n_unknown += 1
                # Extraire les tokens inconnus pour la raison de rejet
                unk_tokens = [
                    re.match(r"<UNK:(.+)>", u).group(1)
                    for u in steno_units
                    if re.match(r"<UNK:(.+)>", u)
                ]
                rejected_rows.append({
                    "article_id":         article_id,
                    "article_title":      article_title,
                    "sentence_raw":       sentence_raw,
                    "sentence_normalized": target_fr_normalized,
                    "reject_reason":      f"unresolved_token ({', '.join(unk_tokens[:5])})",
                })
                continue

            # ── Paire valide ─────────────────────────────────────────────────

            n_converted += 1
            source_steno = " ".join(steno_units)

            candidate_rows.append({
                "pair_id":              n_converted,
                "article_id":          article_id,
                "article_title":       article_title,
                "target_fr_raw":       sentence_raw,
                "target_fr_normalized": target_fr_normalized,
                "source_steno":        source_steno,
                "num_fr_tokens":       len(tokens),
                "num_steno_units":     len(steno_units),
                "coverage_ratio_step2": coverage_ratio,
                "conversion_mode":     "longest_match",
            })

    # ── Écriture des sorties ────────────────────────────────────────────────

    write_csv(
        PROCESSED_DIR / "corpus_pairs_candidate.csv",
        candidate_rows,
        ["pair_id", "article_id", "article_title", "target_fr_raw",
         "target_fr_normalized", "source_steno", "num_fr_tokens",
         "num_steno_units", "coverage_ratio_step2", "conversion_mode"],
    )

    write_csv(
        PROCESSED_DIR / "corpus_pairs_rejected.csv",
        rejected_rows,
        ["article_id", "article_title", "sentence_raw",
         "sentence_normalized", "reject_reason"],
    )

    write_csv(
        INTERIM_DIR / "conversion_debug_samples.csv",
        debug_rows,
        ["article_id", "article_title", "sentence_raw",
         "target_fr_normalized", "tokens", "steno_units",
         "unknown_count", "conversion_ok"],
    )

    print(f"    Phrases lues        : {n_read:,}")
    print(f"    Après préfiltrage   : {n_prefilter:,}")
    print(f"    Converties (paires) : {n_converted:,}")
    print(f"    Rejetées            : {len(rejected_rows):,}")

    return {
        "n_read":       n_read,
        "n_prefilter":  n_prefilter,
        "n_converted":  n_converted,
        "n_rejected":   len(rejected_rows),
        "n_low_cov":    n_low_cov,
        "n_too_short":  n_too_short,
        "n_too_long":   n_too_long,
        "n_noisy":      n_noisy,
        "n_unknown":    n_unknown,
        "n_empty":      n_empty,
        "candidate_rows":       candidate_rows,
        "unresolved_counter":   unresolved_counter,
    }


# ── Étape C : rapports ───────────────────────────────────────────────────────


def step_c_write_reports(stats: dict, lookup_dict: dict) -> None:
    """Génère les fichiers de rapport."""
    print("[C] Génération des rapports…")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    candidate_rows     = stats["candidate_rows"]
    unresolved_counter = stats["unresolved_counter"]

    # ── Statistiques numériques ─────────────────────────────────────────────

    if candidate_rows:
        avg_fr_tokens   = sum(r["num_fr_tokens"]   for r in candidate_rows) / len(candidate_rows)
        avg_steno_units = sum(r["num_steno_units"] for r in candidate_rows) / len(candidate_rows)
    else:
        avg_fr_tokens = avg_steno_units = 0.0

    n_lexicon_entries = len(lookup_dict)
    n_multiword       = sum(1 for k in lookup_dict if len(k) > 1)

    corpus_stats = {
        "n_wiki_sentences_read":     stats["n_read"],
        "n_prefiltered":             stats["n_prefilter"],
        "n_converted_success":       stats["n_converted"],
        "n_rejected_total":          stats["n_rejected"],
        "rejection_breakdown": {
            "low_coverage":          stats["n_low_cov"],
            "too_short":             stats["n_too_short"],
            "too_long":              stats["n_too_long"],
            "noisy_structure":       stats["n_noisy"],
            "unresolved_token":      stats["n_unknown"],
            "empty_after_norm":      stats["n_empty"],
        },
        "corpus_quality": {
            "avg_fr_tokens":         round(avg_fr_tokens, 2),
            "avg_steno_units":       round(avg_steno_units, 2),
        },
        "lexicon": {
            "total_canonical_entries": n_lexicon_entries,
            "multiword_entries":       n_multiword,
            "singleword_entries":      n_lexicon_entries - n_multiword,
        },
        "filters": {
            "min_coverage_ratio":    MIN_COVERAGE,
            "min_tokens":            MIN_TOKENS,
            "max_tokens":            MAX_TOKENS,
            "conversion_mode":       "longest_match_left_to_right",
            "unknown_count_allowed": 0,
        },
        "corpus_sufficient": stats["n_converted"] >= 500,
    }

    json_path = REPORTS_DIR / "corpus_build_stats.json"
    json_path.write_text(
        json.dumps(corpus_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── corpus_pairs_samples.csv ────────────────────────────────────────────

    samples = candidate_rows[:10]
    write_csv(
        REPORTS_DIR / "corpus_pairs_samples.csv",
        samples,
        ["pair_id", "article_id", "article_title", "target_fr_raw",
         "target_fr_normalized", "source_steno", "num_fr_tokens",
         "num_steno_units", "coverage_ratio_step2", "conversion_mode"],
    )

    # ── unresolved_patterns.csv ─────────────────────────────────────────────

    unresolved_rows = [
        {"token": tok, "count": cnt}
        for tok, cnt in unresolved_counter.most_common(200)
    ]
    write_csv(
        REPORTS_DIR / "unresolved_patterns.csv",
        unresolved_rows,
        ["token", "count"],
    )

    # ── corpus_build_report.md ──────────────────────────────────────────────

    verdict = (
        "**Corpus suffisant** pour passer à l'étape 4 (split train/valid/test)."
        if stats["n_converted"] >= 500
        else "**Corpus insuffisant** — envisager une étape 3b d'enrichissement "
             "(plus d'articles Wikipedia ou seuils assouplis)."
    )

    top_unresolved = unresolved_counter.most_common(15)
    top_lines = "\n".join(
        f"  {i+1}. `{tok}` ({cnt} occurrences)"
        for i, (tok, cnt) in enumerate(top_unresolved)
    ) or "  _(aucun token non résolu)_"

    examples_ok  = candidate_rows[:10]
    examples_ok_lines = "\n".join(
        f"  - **FR** : {r['target_fr_normalized']}\n"
        f"    **Sténo** : `{r['source_steno']}`\n"
        f"    _(tokens : {r['num_fr_tokens']}, unités sténo : {r['num_steno_units']})_"
        for r in examples_ok
    ) or "  _(aucune paire générée)_"

    md_report = f"""# Rapport de construction du corpus — Étape 3

## 1. Vue d'ensemble

| Indicateur | Valeur |
|---|---|
| Phrases Wikipedia lues | {stats['n_read']:,} |
| Phrases testées après préfiltrage | {stats['n_prefilter']:,} |
| Paires converties avec succès | {stats['n_converted']:,} |
| Phrases rejetées (total) | {stats['n_rejected']:,} |
| Lexique canonique (entrées) | {n_lexicon_entries:,} |
| dont expressions multi-mots | {n_multiword:,} |

## 2. Raisons de rejet

| Raison | Nombre |
|---|---|
| Couverture < {MIN_COVERAGE} | {stats['n_low_cov']:,} |
| Trop courte (< {MIN_TOKENS} tokens) | {stats['n_too_short']:,} |
| Trop longue (> {MAX_TOKENS} tokens) | {stats['n_too_long']:,} |
| Structure bruitée (|, --, _, \\n) | {stats['n_noisy']:,} |
| Token(s) non résolu(s) en sténo | {stats['n_unknown']:,} |
| Vide après normalisation | {stats['n_empty']:,} |

## 3. Qualité du corpus candidat

| Indicateur | Valeur |
|---|---|
| Longueur moyenne FR (tokens) | {avg_fr_tokens:.2f} |
| Longueur moyenne sténo (unités) | {avg_steno_units:.2f} |

## 4. Tokens non résolus (top 15)

{top_lines}

## 5. Exemples de paires converties

{examples_ok_lines}

## 6. Paramètres appliqués

- Couverture minimale (étape 2b) : `{MIN_COVERAGE}`
- Longueur minimale : `{MIN_TOKENS}` tokens
- Longueur maximale : `{MAX_TOKENS}` tokens
- Stratégie de conversion : longest-match gauche → droite (jusqu'à 6-grammes)
- Critère de validation : `unknown_count == 0`

## 7. Conclusion

{verdict}
"""

    md_path = REPORTS_DIR / "corpus_build_report.md"
    md_path.write_text(md_report, encoding="utf-8")
    print(f"    Rapport MD    → {md_path}")
    print(f"    Stats JSON    → {json_path}")
    print(f"    Samples CSV   → {REPORTS_DIR / 'corpus_pairs_samples.csv'}")


# ── Tests de cohérence ───────────────────────────────────────────────────────


def run_integrity_checks(candidate_rows: list[dict]) -> None:
    """Vérifie la cohérence des paires produites et affiche des exemples."""
    print("\n[D] Tests de cohérence…")

    errors = []
    for r in candidate_rows:
        if not r["source_steno"]:
            errors.append(f"source_steno vide (pair_id={r['pair_id']})")
        if not r["target_fr_normalized"]:
            errors.append(f"target_fr_normalized vide (pair_id={r['pair_id']})")
        if r["num_fr_tokens"] < MIN_TOKENS:
            errors.append(
                f"num_fr_tokens={r['num_fr_tokens']} < {MIN_TOKENS} "
                f"(pair_id={r['pair_id']})"
            )

    if errors:
        print(f"  [ERREUR] {len(errors)} problèmes détectés :")
        for e in errors[:10]:
            print(f"    - {e}")
    else:
        print(f"  OK — {len(candidate_rows):,} paires passent tous les tests.")

    print("\n  10 exemples de paires converties :")
    for r in candidate_rows[:10]:
        print(f"    FR    : {r['target_fr_normalized']}")
        print(f"    Sténo : {r['source_steno']}")
        print()


# ── Point d'entrée ───────────────────────────────────────────────────────────


def main() -> None:
    print("=" * 60)
    print("Étape 3 : construction du corpus de paires sténo → français")
    print("=" * 60)

    # Vérification des fichiers d'entrée
    for p in (LEXICON_PATH, WIKI_PATH):
        if not p.exists():
            print(f"[ERREUR] Fichier introuvable : {p}")
            sys.exit(1)

    # A. Lexique canonique
    lookup_dict = step_a_build_canonical_lexicon()

    # B. Conversion
    stats = step_b_convert_sentences(lookup_dict)

    # C. Rapports
    step_c_write_reports(stats, lookup_dict)

    # D. Tests
    run_integrity_checks(stats["candidate_rows"])

    print("=" * 60)
    print(f"Terminé. {stats['n_converted']:,} paires dans corpus_pairs_candidate.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
