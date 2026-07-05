#!/usr/bin/env python3
"""
build_paired_corpus_v2.py — Étape 3b : construction du corpus v2 avec lexique augmenté.

Reprend exactement la même logique que build_paired_corpus.py (étape 3),
mais utilise lexicon_augmented.csv (lexique canonique + supplément strict).

Produit aussi un rapport de comparaison étape 3 vs étape 3b.

Usage :
    python src/build_paired_corpus_v2.py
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

ROOT           = Path(__file__).resolve().parent.parent
LEXICON_AUG    = ROOT / "data" / "processed" / "lexicon_augmented.csv"
WIKI_PATH      = ROOT / "data" / "interim" / "wiki_sentence_coverage_v2.csv"
STEP3_STATS    = ROOT / "reports" / "corpus_build_stats.json"

PROCESSED_DIR  = ROOT / "data" / "processed"
REPORTS_DIR    = ROOT / "reports"

# ── Mêmes seuils qu'à l'étape 3 ──────────────────────────────────────────────

MIN_COVERAGE   = 0.90
MIN_TOKENS     = 5
MAX_TOKENS     = 20

# ── Helpers ───────────────────────────────────────────────────────────────────


def is_clean_sentence(sentence: str) -> bool:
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


# ── Conversion avec lexique augmenté ─────────────────────────────────────────


def build_lookup_from_augmented(path: Path) -> dict:
    """
    Construit le lookup_dict depuis lexicon_augmented.csv.
    Format : fr_entry_normalized, fr_token_count, steno_canonical, ...
    Clé = tuple(tokens), Valeur = steno_canonical.
    """
    lookup_dict: dict[tuple, str] = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fr_entry = row["fr_entry_normalized"].strip()
            steno    = row["steno_canonical"].strip()
            if fr_entry and steno:
                tokens = tuple(fr_entry.split())
                # En cas de doublon, garder la première occurrence
                if tokens not in lookup_dict:
                    lookup_dict[tokens] = steno
    return lookup_dict


def convert_sentences(lookup_dict: dict) -> dict:
    """Même pipeline que l'étape 3 sur le même échantillon Wikipedia."""
    candidate_rows: list[dict] = []
    rejected_rows:  list[dict] = []
    unresolved_counter: Counter = Counter()

    n_read = n_prefilter = n_converted = 0
    n_low_cov = n_too_short = n_too_long = n_noisy = n_unknown = n_empty = 0

    # Garde trace des phrases débloquées grâce au supplément
    # (celles qui passent maintenant mais échoueraient sans le supplément)
    newly_resolved: list[dict] = []

    with open(WIKI_PATH, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            n_read += 1
            article_id    = row["article_id"]
            article_title = row["article_title"]
            sentence_raw  = row["sentence_raw"]
            sentence_nfc  = row["sentence_nfc"]
            num_tokens    = int(row["num_tokens"])
            coverage_ratio = float(row["coverage_ratio"])

            if coverage_ratio < MIN_COVERAGE:
                n_low_cov += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sentence_raw, "sentence_normalized": "",
                    "reject_reason": f"low_coverage ({coverage_ratio:.3f})",
                })
                continue

            if num_tokens < MIN_TOKENS:
                n_too_short += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sentence_raw, "sentence_normalized": "",
                    "reject_reason": f"too_short ({num_tokens} tokens)",
                })
                continue

            if num_tokens > MAX_TOKENS:
                n_too_long += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sentence_raw, "sentence_normalized": "",
                    "reject_reason": f"too_long ({num_tokens} tokens)",
                })
                continue

            if not is_clean_sentence(sentence_nfc):
                n_noisy += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sentence_raw, "sentence_normalized": "",
                    "reject_reason": "noisy_structure",
                })
                continue

            n_prefilter += 1

            target_fr_normalized = normalize_fr_target(sentence_nfc)
            if not target_fr_normalized:
                n_empty += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sentence_raw,
                    "sentence_normalized": target_fr_normalized,
                    "reject_reason": "empty_after_normalization",
                })
                continue

            tokens = tokenize_v2(target_fr_normalized)
            if len(tokens) < MIN_TOKENS:
                n_too_short += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sentence_raw,
                    "sentence_normalized": target_fr_normalized,
                    "reject_reason": f"too_short_after_norm ({len(tokens)} tokens)",
                })
                continue
            if len(tokens) > MAX_TOKENS:
                n_too_long += 1
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sentence_raw,
                    "sentence_normalized": target_fr_normalized,
                    "reject_reason": f"too_long_after_norm ({len(tokens)} tokens)",
                })
                continue

            steno_units, unknown_count = convert_sentence_to_steno(tokens, lookup_dict)

            for unit in steno_units:
                m = re.match(r"<UNK:(.+)>", unit)
                if m:
                    unresolved_counter[m.group(1)] += 1

            if unknown_count > 0:
                n_unknown += 1
                unk_tokens = [
                    re.match(r"<UNK:(.+)>", u).group(1)
                    for u in steno_units if re.match(r"<UNK:(.+)>", u)
                ]
                rejected_rows.append({
                    "article_id": article_id, "article_title": article_title,
                    "sentence_raw": sentence_raw,
                    "sentence_normalized": target_fr_normalized,
                    "reject_reason": f"unresolved_token ({', '.join(unk_tokens[:5])})",
                })
                continue

            n_converted += 1
            source_steno = " ".join(steno_units)

            # Détecte si cette phrase était aussi dans step3 rejected pour unresolved
            # (on mémorise les nouvelles paires pour le rapport de comparaison)
            newly_resolved.append({
                "target_fr_normalized": target_fr_normalized,
                "source_steno": source_steno,
            })

            candidate_rows.append({
                "pair_id":               n_converted,
                "article_id":            article_id,
                "article_title":         article_title,
                "target_fr_raw":         sentence_raw,
                "target_fr_normalized":  target_fr_normalized,
                "source_steno":          source_steno,
                "num_fr_tokens":         len(tokens),
                "num_steno_units":       len(steno_units),
                "coverage_ratio_step2":  coverage_ratio,
                "conversion_mode":       "longest_match_augmented",
            })

    write_csv(
        PROCESSED_DIR / "corpus_pairs_candidate_v2.csv",
        candidate_rows,
        ["pair_id", "article_id", "article_title", "target_fr_raw",
         "target_fr_normalized", "source_steno", "num_fr_tokens",
         "num_steno_units", "coverage_ratio_step2", "conversion_mode"],
    )
    write_csv(
        PROCESSED_DIR / "corpus_pairs_rejected_v2.csv",
        rejected_rows,
        ["article_id", "article_title", "sentence_raw",
         "sentence_normalized", "reject_reason"],
    )

    print(f"    Phrases lues       : {n_read:,}")
    print(f"    Après préfiltrage  : {n_prefilter:,}")
    print(f"    Converties v2      : {n_converted:,}")
    print(f"    Rejetées v2        : {len(rejected_rows):,}")

    return {
        "n_read": n_read, "n_prefilter": n_prefilter,
        "n_converted": n_converted, "n_rejected": len(rejected_rows),
        "n_low_cov": n_low_cov, "n_too_short": n_too_short,
        "n_too_long": n_too_long, "n_noisy": n_noisy,
        "n_unknown": n_unknown, "n_empty": n_empty,
        "candidate_rows": candidate_rows,
        "unresolved_counter": unresolved_counter,
    }


# ── Rapports ─────────────────────────────────────────────────────────────────


def write_reports(stats: dict, lookup_dict: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    candidate_rows = stats["candidate_rows"]
    unresolved_counter = stats["unresolved_counter"]

    if candidate_rows:
        avg_fr     = sum(r["num_fr_tokens"]   for r in candidate_rows) / len(candidate_rows)
        avg_steno  = sum(r["num_steno_units"] for r in candidate_rows) / len(candidate_rows)
    else:
        avg_fr = avg_steno = 0.0

    corpus_stats = {
        "version": "3b",
        "n_wiki_sentences_read":  stats["n_read"],
        "n_prefiltered":          stats["n_prefilter"],
        "n_converted_success":    stats["n_converted"],
        "n_rejected_total":       stats["n_rejected"],
        "rejection_breakdown": {
            "low_coverage":       stats["n_low_cov"],
            "too_short":          stats["n_too_short"],
            "too_long":           stats["n_too_long"],
            "noisy_structure":    stats["n_noisy"],
            "unresolved_token":   stats["n_unknown"],
            "empty_after_norm":   stats["n_empty"],
        },
        "corpus_quality": {
            "avg_fr_tokens":   round(avg_fr, 2),
            "avg_steno_units": round(avg_steno, 2),
        },
        "corpus_sufficient": stats["n_converted"] >= 500,
    }

    (REPORTS_DIR / "corpus_build_stats_v2.json").write_text(
        json.dumps(corpus_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    write_csv(
        REPORTS_DIR / "corpus_pairs_samples_v2.csv",
        candidate_rows[:10],
        ["pair_id", "article_id", "article_title", "target_fr_raw",
         "target_fr_normalized", "source_steno", "num_fr_tokens",
         "num_steno_units", "coverage_ratio_step2", "conversion_mode"],
    )

    # ── Rapport MD v2 ────────────────────────────────────────────────────────

    verdict = (
        "**Corpus suffisant** pour passer à l'étape 4 (split train/valid/test)."
        if stats["n_converted"] >= 500
        else "**Corpus encore insuffisant** — envisager d'élargir Wikipedia ou "
             "assouplir les seuils."
    )

    top_unresolved = unresolved_counter.most_common(10)
    top_lines = "\n".join(
        f"  {i+1}. `{tok}` ({cnt})"
        for i, (tok, cnt) in enumerate(top_unresolved)
    ) or "  _(aucun)_"

    ex_lines = "\n".join(
        f"  - **FR** : {r['target_fr_normalized']}\n"
        f"    **Sténo** : `{r['source_steno']}`"
        for r in candidate_rows[:10]
    ) or "  _(aucune paire)_"

    md_v2 = f"""# Rapport corpus v2 — Étape 3b

## Vue d'ensemble

| Indicateur | Valeur |
|---|---|
| Phrases Wikipedia lues | {stats['n_read']:,} |
| Après préfiltrage | {stats['n_prefilter']:,} |
| Paires converties avec succès | **{stats['n_converted']:,}** |
| Phrases rejetées | {stats['n_rejected']:,} |

## Raisons de rejet

| Raison | Nombre |
|---|---|
| Couverture < {MIN_COVERAGE} | {stats['n_low_cov']:,} |
| Trop courte | {stats['n_too_short']:,} |
| Trop longue | {stats['n_too_long']:,} |
| Structure bruitée | {stats['n_noisy']:,} |
| Token(s) non résolu(s) | {stats['n_unknown']:,} |

## Qualité

| Indicateur | Valeur |
|---|---|
| Longueur moyenne FR | {avg_fr:.2f} tokens |
| Longueur moyenne sténo | {avg_steno:.2f} unités |

## Tokens encore non résolus (top 10)

{top_lines}

## Exemples de paires

{ex_lines}

## Conclusion

{verdict}
"""
    (REPORTS_DIR / "corpus_build_report_v2.md").write_text(md_v2, encoding="utf-8")


def write_comparison(stats_v1: dict, stats_v2: dict, supplement_path: Path) -> None:
    """Rapport de comparaison étape 3 vs étape 3b."""
    n1 = stats_v1.get("n_converted_success", 0)
    n2 = stats_v2["n_converted"]
    gain_abs = n2 - n1
    gain_rel = (gain_abs / n1 * 100) if n1 > 0 else float("inf")

    # Mots récupérés grâce au supplément
    sup_words = []
    if supplement_path.exists():
        with open(supplement_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                sup_words.append(row)
    sup_words.sort(key=lambda r: -int(r.get("evidence_count", 0)))

    top_recovered = "\n".join(
        f"| `{r['fr_word']}` | `{r['steno_canonical']}` | {r['evidence_count']} |"
        for r in sup_words[:15]
    )

    # Exemples de nouvelles paires (non présentes dans v1 rejected → unresolved)
    new_pairs_path = ROOT / "data" / "processed" / "corpus_pairs_candidate_v2.csv"
    old_pairs_path = ROOT / "data" / "processed" / "corpus_pairs_candidate.csv"

    old_targets = set()
    if old_pairs_path.exists():
        with open(old_pairs_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                old_targets.add(row["target_fr_normalized"])

    new_examples = []
    if new_pairs_path.exists():
        with open(new_pairs_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["target_fr_normalized"] not in old_targets:
                    new_examples.append(row)
                    if len(new_examples) >= 10:
                        break

    new_ex_lines = "\n".join(
        f"  - **FR** : {r['target_fr_normalized']}\n"
        f"    **Sténo** : `{r['source_steno']}`"
        for r in new_examples
    ) or "  _(aucune nouvelle paire)_"

    top_mots = ", ".join("`" + r["fr_word"] + "`" for r in sup_words[:5]) if sup_words else "—"
    if n2 >= 500:
        sufficiency = "Le corpus v2 est maintenant **suffisant** pour passer à l'étape 4."
    else:
        sufficiency = "Le corpus v2 reste **insuffisant**. Envisager une étape 3c avec plus de sources Wikipedia."

    n1_str = f"{n1:,}" if isinstance(n1, int) else str(n1)
    unk_v1 = stats_v1.get("rejection_breakdown", {}).get("unresolved_token", "?")

    md = (
        "# Comparaison Étape 3 vs Étape 3b\n\n"
        "## Résultat global\n\n"
        "| Indicateur | Étape 3 | Étape 3b | Gain |\n"
        "|---|---|---|---|\n"
        f"| Paires converties | {n1_str} | {n2:,} | **+{gain_abs:,} ({gain_rel:.1f}%)** |\n"
        f"| Tokens non résolus | {unk_v1} | {stats_v2['n_unknown']:,} | — |\n\n"
        "## Mots récupérés grâce au supplément strict\n\n"
        "| Mot | Sténo inféré | Preuves |\n"
        "|---|---|---|\n"
        f"{top_recovered}\n\n"
        "## Exemples de phrases débloquées par le supplément\n\n"
        f"{new_ex_lines}\n\n"
        "## Analyse\n\n"
        f"Le supplément strict a permis de récupérer **{gain_abs:,} paires supplémentaires**\n"
        f"(+{gain_rel:.1f}%) en ajoutant {len(sup_words)} mots au lexique.\n\n"
        f"Les mots les plus impactants : {top_mots}.\n\n"
        f"{sufficiency}\n"
    )
    (REPORTS_DIR / "corpus_comparison_step3_vs_3b.md").write_text(md, encoding="utf-8")
    print(f"    Comparaison → {REPORTS_DIR / 'corpus_comparison_step3_vs_3b.md'}")


ROOT = Path(__file__).resolve().parent.parent


# ── Tests de cohérence ───────────────────────────────────────────────────────


def run_integrity_checks(candidate_rows: list[dict]) -> None:
    print("\n[D] Tests de cohérence…")
    errors = []
    for r in candidate_rows:
        if not r["source_steno"]:
            errors.append(f"source_steno vide (pair_id={r['pair_id']})")
        if not r["target_fr_normalized"]:
            errors.append(f"target_fr_normalized vide (pair_id={r['pair_id']})")
        if r["num_fr_tokens"] < MIN_TOKENS:
            errors.append(f"num_fr_tokens={r['num_fr_tokens']} (pair_id={r['pair_id']})")

    if errors:
        print(f"  [ERREUR] {len(errors)} problèmes :")
        for e in errors[:10]:
            print(f"    - {e}")
    else:
        print(f"  OK — {len(candidate_rows):,} paires passent tous les tests.")

    print("\n  10 exemples de nouvelles paires :")
    for r in candidate_rows[:10]:
        print(f"    FR    : {r['target_fr_normalized']}")
        print(f"    Sténo : {r['source_steno']}")
        print()


# ── Point d'entrée ───────────────────────────────────────────────────────────


def main() -> None:
    print("=" * 60)
    print("Étape 3b — Construction du corpus v2 (lexique augmenté)")
    print("=" * 60)

    for p in (LEXICON_AUG, WIKI_PATH):
        if not p.exists():
            print(f"[ERREUR] Fichier introuvable : {p}")
            sys.exit(1)

    # Charger lexique augmenté
    print("[A] Chargement du lexique augmenté…")
    lookup_dict = build_lookup_from_augmented(LEXICON_AUG)
    print(f"    {len(lookup_dict):,} entrées dans le lookup")

    # Conversion
    print("[B] Conversion des phrases Wikipedia (mêmes filtres qu'étape 3)…")
    stats_v2 = convert_sentences(lookup_dict)

    # Rapports
    print("[C] Génération des rapports…")
    write_reports(stats_v2, lookup_dict)

    # Comparaison v1 vs v2
    stats_v1 = {}
    if STEP3_STATS.exists():
        stats_v1 = json.loads(STEP3_STATS.read_text(encoding="utf-8"))
    write_comparison(
        stats_v1,
        stats_v2,
        PROCESSED_DIR / "lexicon_supplement_strict.csv",
    )

    # Tests
    run_integrity_checks(stats_v2["candidate_rows"])

    n1 = stats_v1.get("n_converted_success", "?")
    n2 = stats_v2["n_converted"]
    print("=" * 60)
    print(f"Étape 3 : {n1} paires")
    print(f"Étape 3b: {n2} paires  (+{n2 - (n1 or 0)})")
    print("=" * 60)


if __name__ == "__main__":
    main()
