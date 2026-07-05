#!/usr/bin/env python3
"""
measure_wiki_coverage_v2.py — Couverture lexicale sténo sur Wikipedia FR (v2).

Corrections v2 :
  - Lexique chargé en tokenisant les fr_key (multi-mots → tokens individuels).
    « le », « les », « dans », « sa »… sont récupérés via des entrées multi-mots.
  - Apostrophe typographique U+2019 normalisée en U+0027 avant toute comparaison.
  - Tokeniseur v2 sans dépendance à re.IGNORECASE pour les accents → plus de
    découpage de « François » en « fran » + « ois ».
  - Filtres de phrases renforcés (|, --, _, majuscules internes, etc.).
  - Diagnostic des 200 tokens inconnus les plus fréquents.
  - Rapport v2 avec comparaison v1 vs v2.

Usage :
    python src/measure_wiki_coverage_v2.py
    python src/measure_wiki_coverage_v2.py --max-articles 200 --max-sentences 5000
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sentence_utils_v2 import (
    make_compare_key,
    normalize_nfc,
    normalize_apostrophes,
    split_sentences,
    tokenize_v2,
    is_valid_sentence_v2,
    _TOKEN_RE_V2,
)

# ── Constantes ─────────────────────────────────────────────────────────────────

MAX_ARTICLES       = 200
MAX_SENTENCES      = 5_000
TOP_N_UNKNOWN      = 200
EXAMPLE_N          = 10
HIGH_COV_THRESHOLD = 0.95
LOW_COV_THRESHOLD  = 0.70

# ── Chargement du lexique ──────────────────────────────────────────────────────


def load_known_compare_keys(lexicon_path: Path) -> set[str]:
    """
    Construit l'ensemble des tokens connus à partir de lexicon_train_valid.csv.

    Différence v2 vs v1 :
      - On TOKENISE chaque fr_key (les entrées multi-mots comme « quelque chose »
        ou « d'entre » contribuent leurs tokens individuels au set de référence).
      - On normalise les apostrophes (U+2019 → U+0027) dans la clé.

    Résultat : ~185 000 tokens uniques vs ~210 000 fr_key brutes en v1,
    mais les mots courants (le, les, dans, sa…) sont désormais inclus.
    """
    df = pd.read_csv(lexicon_path, usecols=["fr_key"], dtype=str)
    known: set[str] = set()
    for raw_key in df["fr_key"].dropna():
        normalized = make_compare_key(raw_key)   # NFC + apo + lower + strip
        for tok in tokenize_v2(normalized):
            known.add(tok)
    print(f"  Lexique chargé : {len(df):,} fr_key → {len(known):,} tokens connus uniques")
    return known


def save_known_keys(keys: set[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(keys)))
    print(f"  → {out_path}  ({len(keys):,} entrées)")


# ── Couverture d'une phrase ────────────────────────────────────────────────────


def compute_coverage(tokens: list[str], known: set[str]) -> dict:
    n = len(tokens)
    known_toks   = [t for t in tokens if t in known]
    unknown_toks = [t for t in tokens if t not in known]
    ratio = len(known_toks) / n if n > 0 else 0.0
    return {
        "num_tokens":        n,
        "known_tokens":      len(known_toks),
        "unknown_tokens":    len(unknown_toks),
        "coverage_ratio":    round(ratio, 6),
        "unknown_token_list": " | ".join(unknown_toks),
    }


# ── Pipeline Wikipedia ─────────────────────────────────────────────────────────


def stream_wikipedia(
    max_articles: int,
    max_sentences: int,
    known: set[str],
) -> tuple[list[dict], int, int]:
    """
    Streame Wikipedia FR via Hugging Face datasets.
    Retourne (records, articles_seen, sentences_extracted).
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

    records: list[dict] = []
    articles_seen      = 0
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

            # Normalisation NFC + apostrophes avant tokenisation
            sent_nfc = normalize_apostrophes(
                normalize_nfc(sent_raw)
            ).strip()

            tokens = tokenize_v2(sent_nfc)

            if not is_valid_sentence_v2(sent_nfc, tokens):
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
            print(
                f"  Articles parcourus : {articles_seen:>4} | "
                f"Phrases retenues : {len(records):>5}",
                flush=True,
            )

    print(f"\n  Articles parcourus    : {articles_seen:,}")
    print(f"  Phrases extraites     : {sentences_extracted:,}")
    print(f"  Phrases retenues      : {len(records):,}")
    return records, articles_seen, sentences_extracted


# ── Statistiques globales ──────────────────────────────────────────────────────


def compute_global_stats(
    df: pd.DataFrame,
    articles_seen: int,
    sentences_extracted: int,
    known: set[str],
) -> tuple[dict, Counter]:
    total_tokens  = int(df["num_tokens"].sum())
    total_known   = int(df["known_tokens"].sum())
    total_unknown = int(df["unknown_tokens"].sum())

    pct_known   = round(total_known   / total_tokens * 100, 2) if total_tokens else 0.0
    pct_unknown = round(total_unknown / total_tokens * 100, 2) if total_tokens else 0.0

    all_known_set:   set[str] = set()
    all_unknown_set: set[str] = set()
    unknown_counter: Counter  = Counter()

    for _, row in df.iterrows():
        toks = tokenize_v2(row["sentence_nfc"])
        for t in toks:
            if t in known:
                all_known_set.add(t)
            else:
                all_unknown_set.add(t)
                unknown_counter[t] += 1

    n = len(df)

    stats = {
        "articles_parcourues":          articles_seen,
        "phrases_extraites":            sentences_extracted,
        "phrases_retenues":             n,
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
    }
    return stats, unknown_counter


# ── Diagnostic des tokens inconnus ────────────────────────────────────────────


def build_unknown_diagnostics(
    top_unknown: list[tuple[str, int]],
    lexicon_path: Path,
) -> pd.DataFrame:
    """
    Pour chaque token inconnu fréquent, indique :
      - exists_in_lexicon_exact        : présent tel quel dans fr_key
      - exists_in_lexicon_after_apo    : présent après normalisation apostrophes
      - exists_in_lexicon_after_casefold : présent après casefold
      - likely_issue_type
    """
    df_lex = pd.read_csv(lexicon_path, usecols=["fr_key"], dtype=str)
    fr_keys_raw     = set(df_lex["fr_key"].dropna().str.strip())
    fr_keys_apo     = {normalize_apostrophes(k).strip() for k in fr_keys_raw}
    fr_keys_casefold = {k.casefold() for k in fr_keys_raw}

    rows = []
    for token, occ in top_unknown:
        exact    = token in fr_keys_raw
        apo_norm = normalize_apostrophes(token) in fr_keys_apo
        casefold = token.casefold() in fr_keys_casefold

        # Déduction du type probable
        has_digit   = any(c.isdigit() for c in token)
        is_short    = len(token) <= 2
        looks_noise = has_digit or is_short

        if exact:
            # Devrait être trouvé par le pipeline v2 → incohérence
            issue = "unclear"
        elif apo_norm and not exact:
            # L'apostrophe était le problème (résiduel v1)
            issue = "apostrophe_mismatch"
        elif casefold and not exact:
            # Casse différente (ne devrait pas arriver en v2)
            issue = "unclear"
        elif looks_noise:
            issue = "filter_noise"
        else:
            issue = "truly_oov"

        rows.append({
            "token":                                   token,
            "occurrences":                             occ,
            "exists_in_lexicon_exact":                 exact,
            "exists_in_lexicon_after_apostrophe_normalization": apo_norm,
            "exists_in_lexicon_after_casefold":        casefold,
            "likely_issue_type":                       issue,
        })

    return pd.DataFrame(rows)


# ── Rapport Markdown v2 ────────────────────────────────────────────────────────


def render_markdown_v2(
    stats: dict,
    stats_v1: dict | None,
    top_unknown: list[tuple],
    diag_df: pd.DataFrame,
) -> str:
    n = stats["phrases_retenues"]
    lines = [
        "# Rapport de couverture lexicale v2 — Wikipedia FR",
        "",
        "## Vue d'ensemble (v2)",
        "",
        "| Métrique | Valeur |",
        "|---|---|",
        f"| Articles parcourus | {stats['articles_parcourues']:,} |",
        f"| Phrases extraites (brut) | {stats['phrases_extraites']:,} |",
        f"| Phrases retenues (après filtres) | {stats['phrases_retenues']:,} |",
        f"| Total tokens | {stats['total_tokens']:,} |",
        f"| Tokens connus (%) | {stats['pct_tokens_connus']} % |",
        f"| Tokens inconnus (%) | {stats['pct_tokens_inconnus']} % |",
        f"| Tokens uniques connus | {stats['tokens_uniques_connus']:,} |",
        f"| Tokens uniques inconnus | {stats['tokens_uniques_inconnus']:,} |",
        "",
        "## Distribution de couverture par phrase (v2)",
        "",
        "| Seuil | Phrases | % du total |",
        "|---|---|---|",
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
    ]

    # Comparaison v1 vs v2
    if stats_v1:
        lines += [
            "## Comparaison v1 → v2",
            "",
            "| Métrique | v1 | v2 | Δ |",
            "|---|---|---|---|",
        ]
        metrics = [
            ("Phrases retenues",         "phrases_retenues",          ""),
            ("Total tokens",             "total_tokens",              ""),
            ("Tokens connus (%)",         "pct_tokens_connus",         " %"),
            ("Tokens inconnus (%)",       "pct_tokens_inconnus",       " %"),
            ("Tokens uniques connus",     "tokens_uniques_connus",     ""),
            ("Tokens uniques inconnus",   "tokens_uniques_inconnus",   ""),
            ("Phrases couv. = 100 %",     "phrases_couverture_100pct", ""),
            ("Phrases couv. ≥ 95 %",      "phrases_couverture_gte95pct", ""),
            ("Phrases couv. ≥ 90 %",      "phrases_couverture_gte90pct", ""),
            ("Phrases couv. ≥ 80 %",      "phrases_couverture_gte80pct", ""),
            ("Phrases couv. ≥ 70 %",      "phrases_couverture_gte70pct", ""),
        ]
        for label, key, unit in metrics:
            v1 = stats_v1.get(key, "—")
            v2 = stats.get(key, "—")
            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                delta_val = v2 - v1
                sign = "+" if delta_val >= 0 else ""
                delta = f"{sign}{delta_val:.2f}{unit}" if isinstance(delta_val, float) else f"{sign}{delta_val:,}"
                lines.append(f"| {label} | {v1:,}{unit} | {v2:,}{unit} | {delta} |")
            else:
                lines.append(f"| {label} | {v1} | {v2} | — |")
        lines += [""]

    # Causes des faux inconnus (analyse)
    lines += [
        "## Analyse des causes de faux inconnus (v1 → v2)",
        "",
        "### Bug 1 — Clé de lookup non-tokenisée (principal)",
        "",
        "En v1, le set de référence était construit à partir des `fr_key` brutes :",
        "une entrée multi-mots comme `quelque chose` ou `d'entre` était ajoutée",
        "telle quelle, sans tokenisation. Lors de la comparaison token par token",
        "sur Wikipedia, `quelque`, `chose`, `d`, `entre` n'étaient pas trouvés.",
        "",
        "**Correction v2** : chaque `fr_key` est tokenisée avant d'être ajoutée",
        "au set de référence. Résultat : `le`, `les`, `dans`, `sa`, `entre`, `être`…",
        "sont désormais connus (issus d'entrées multi-mots du lexique).",
        "",
        "### Bug 2 — Apostrophe typographique vs droite",
        "",
        "Wikipedia utilise `'` (U+2019, apostrophe typographique) ; le lexique",
        "utilise `'` (U+0027, apostrophe droite ASCII). En v1, `d'entre`, `n'est`,",
        "`qu'il`… étaient systématiquement marqués inconnus malgré leur présence",
        "dans le lexique.",
        "",
        "**Correction v2** : normalisation U+2019 → U+0027 appliquée avant toute",
        "tokenisation et comparaison.",
        "",
        "### Bug 3 — Tokeniseur : `re.IGNORECASE` non fiable pour les accents",
        "",
        "En v1, le tokeniseur utilisait `re.IGNORECASE` avec une classe de lettres",
        "minuscules. Pour certains caractères non-ASCII (ç, œ…), Python peut ne pas",
        "appliquer la correspondance insensible à la casse, causant des découpages",
        "comme `François` → `fran` + `ois`.",
        "",
        "**Correction v2** : classe de lettres explicite incluant majuscules et",
        "minuscules (`[a-zA-ZàâäçéèêëîïôùûüÿæœÀÂÄÇÉÈÊËÎÏÔÙÛÜŸÆŒ]`), sans",
        "`re.IGNORECASE`.",
        "",
        "### Filtres renforcés",
        "",
        "En v1, des phrases avec tableaux wikitext (`|`), listes (`--`), noms",
        "techniques (`_`), suites de noms propres… passaient les filtres et",
        "dégradaient la couverture avec du bruit lexical.",
        "",
        "**Correction v2** : rejet explicite des signaux de bruit, seuil chiffres",
        "abaissé à 15 %, rejet des phrases avec ratio de majuscules internes > 50 %.",
        "",
        "## Diagnostic des tokens inconnus restants (v2)",
        "",
        "| Type | Nombre de tokens dans le top 200 |",
        "|---|---|",
    ]

    type_counts = diag_df["likely_issue_type"].value_counts()
    for issue_type, cnt in type_counts.items():
        lines.append(f"| {issue_type} | {cnt} |")
    lines += [""]

    lines += [
        f"## Top {len(top_unknown)} mots inconnus les plus fréquents (v2)",
        "",
        "| Rang | Token | Occurrences |",
        "|---|---|---|",
    ]
    for i, (token, count) in enumerate(top_unknown, 1):
        lines.append(f"| {i} | {token} | {count} |")
    lines.append("")

    lines += [
        "## Commentaire sur la qualité des phrases retenues",
        "",
        "Les filtres v2 renforcés (rejet `|`, `--`, `_`, majuscules internes,",
        "saut de ligne interne) permettent d'écarter les lignes de tableau,",
        "bibliographies, listes et suites de noms propres qui dégradaient",
        "la mesure en v1. Les phrases retenues sont plus représentatives du",
        "français courant, ce qui fiabilise la mesure de couverture avant",
        "la construction du corpus sténo → français (étape 3).",
        "",
    ]

    return "\n".join(lines)


# ── Rapport de normalisation ───────────────────────────────────────────────────


def render_normalization_diagnostics(diag_df: pd.DataFrame) -> str:
    lines = [
        "# Diagnostic de normalisation — Tokens inconnus v2",
        "",
        "Ce fichier détaille les 200 tokens inconnus les plus fréquents après",
        "application du pipeline v2 (apostrophes normalisées, tokeniseur corrigé,",
        "lexique tokenisé).",
        "",
        "## Répartition par type de problème",
        "",
        "| Type | Définition | Tokens |",
        "|---|---|---|",
        "| `truly_oov`           | Absent du lexique train_valid | — |",
        "| `apostrophe_mismatch` | Présent après normalisation apo (résiduel v1) | — |",
        "| `filter_noise`        | Contient des chiffres ou est très court | — |",
        "| `unclear`             | Présent dans fr_key brut mais pas trouvé | — |",
        "",
    ]

    for issue_type, group in diag_df.groupby("likely_issue_type"):
        lines += [
            f"## Type : `{issue_type}` ({len(group)} tokens)",
            "",
            "| Token | Occ. | Exact | Apo norm. | Casefold |",
            "|---|---|---|---|---|",
        ]
        for _, row in group.head(30).iterrows():
            exact    = "✓" if row["exists_in_lexicon_exact"] else "✗"
            apo      = "✓" if row["exists_in_lexicon_after_apostrophe_normalization"] else "✗"
            casefold = "✓" if row["exists_in_lexicon_after_casefold"] else "✗"
            lines.append(
                f"| {row['token']} | {row['occurrences']} "
                f"| {exact} | {apo} | {casefold} |"
            )
        if len(group) > 30:
            lines.append(f"| *(+{len(group)-30} autres…)* | | | | |")
        lines.append("")

    return "\n".join(lines)


# ── Affichage console ─────────────────────────────────────────────────────────


def print_stats(stats: dict) -> None:
    w = 58
    print(f"\n{'═'*w}")
    print("  RÉSULTATS v2 — Couverture lexicale Wikipedia FR")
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
    def pline(label: str, key: str) -> None:
        v   = stats[key]
        pct = v / n * 100 if n else 0
        print(f"  {label:<33}: {v:>6,}  ({pct:.1f} %)")
    pline("Phrases couverture = 100 %",    "phrases_couverture_100pct")
    pline("Phrases couverture ≥ 95 %",     "phrases_couverture_gte95pct")
    pline("Phrases couverture ≥ 90 %",     "phrases_couverture_gte90pct")
    pline("Phrases couverture ≥ 80 %",     "phrases_couverture_gte80pct")
    pline("Phrases couverture ≥ 70 %",     "phrases_couverture_gte70pct")
    print(f"{'═'*w}")


def print_examples(df: pd.DataFrame) -> None:
    high = df[df["coverage_ratio"] >= HIGH_COV_THRESHOLD].nlargest(EXAMPLE_N, "coverage_ratio")
    low  = df[df["coverage_ratio"] <  LOW_COV_THRESHOLD ].nsmallest(EXAMPLE_N, "coverage_ratio")

    print(f"\n{'─'*72}")
    print(f"  {EXAMPLE_N} phrases à FORTE couverture (≥ {HIGH_COV_THRESHOLD*100:.0f} %)")
    print(f"{'─'*72}")
    for _, r in high.iterrows():
        print(f"  [{r['coverage_ratio']*100:5.1f}%] {r['sentence_nfc'][:80]}")

    print(f"\n{'─'*72}")
    print(f"  {EXAMPLE_N} phrases à FAIBLE couverture (< {LOW_COV_THRESHOLD*100:.0f} %)")
    print(f"{'─'*72}")
    for _, r in low.iterrows():
        unk = r["unknown_token_list"][:60] if r["unknown_token_list"] else "—"
        print(f"  [{r['coverage_ratio']*100:5.1f}%] {r['sentence_nfc'][:60]}")
        print(f"           inconnus : {unk}")


# ── Tests intégrés ────────────────────────────────────────────────────────────


def run_tests(df: pd.DataFrame) -> bool:
    print(f"\n{'─'*58}")
    print("  TESTS")
    print(f"{'─'*58}")
    all_ok = True

    # Test 1 : coverage_ratio ∈ [0, 1]
    bad_ratio = (~df["coverage_ratio"].between(0.0, 1.0)).sum()
    status = "OK" if bad_ratio == 0 else f"ECHEC ({bad_ratio} hors [0,1])"
    print(f"  [1] coverage_ratio ∈ [0,1] ................. {status}")
    all_ok &= (bad_ratio == 0)

    # Test 2 : known + unknown == num_tokens
    mismatch = (df["known_tokens"] + df["unknown_tokens"] != df["num_tokens"]).sum()
    status = "OK" if mismatch == 0 else f"ECHEC ({mismatch} lignes)"
    print(f"  [2] known + unknown = num_tokens ........... {status}")
    all_ok &= (mismatch == 0)

    # Test 3 : toutes les phrases ont >= 5 tokens
    too_short = (df["num_tokens"] < 5).sum()
    status = "OK" if too_short == 0 else f"ECHEC ({too_short} phrases < 5 tokens)"
    print(f"  [3] num_tokens >= 5 ........................ {status}")
    all_ok &= (too_short == 0)

    # Test 4 : François non découpé
    from sentence_utils_v2 import tokenize_v2 as _tok
    toks_fr = _tok("François est né à Lyon.")
    fran_split = "fran" in toks_fr or "ois" in toks_fr
    status = "OK — ['fran','ois'] absents" if not fran_split else f"ECHEC — tokens : {toks_fr}"
    print(f"  [4] « François » non découpé ............... {status}")
    all_ok &= (not fran_split)

    # Test 5 : phrase avec | rejetée
    from sentence_utils_v2 import is_valid_sentence_v2 as _filt, tokenize_v2 as _tok2
    noise_sent = "Colonne A | Colonne B | Colonne C avec du texte ici"
    noise_toks = _tok2(noise_sent)
    noise_rejected = not _filt(noise_sent, noise_toks)
    status = "OK — phrase | rejetée" if noise_rejected else "ECHEC — phrase | non rejetée"
    print(f"  [5] Phrase avec '|' rejetée ................ {status}")
    all_ok &= noise_rejected

    print(f"\n  Résultat global : {'TOUS OK' if all_ok else 'DES ERREURS ONT ÉTÉ DÉTECTÉES'}")
    return all_ok


# ── Entrée principale ─────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mesure de couverture lexicale sténo sur Wikipedia FR (v2)."
    )
    parser.add_argument(
        "--lexicon",
        default="data/processed/lexicon_train_valid.csv",
        help="Chemin vers le CSV du lexique train_valid",
    )
    parser.add_argument(
        "--max-articles", type=int, default=MAX_ARTICLES,
        help=f"Nombre max d'articles Wikipedia à parcourir (défaut: {MAX_ARTICLES})",
    )
    parser.add_argument(
        "--max-sentences", type=int, default=MAX_SENTENCES,
        help=f"Nombre max de phrases retenues (défaut: {MAX_SENTENCES})",
    )
    parser.add_argument("--out-interim",   default="data/interim")
    parser.add_argument("--out-processed", default="data/processed")
    parser.add_argument("--reports-dir",   default="reports")
    parser.add_argument(
        "--v1-stats",
        default="reports/wiki_coverage_stats.json",
        help="JSON de stats v1 pour la comparaison (optionnel)",
    )
    args = parser.parse_args()

    interim_dir   = Path(args.out_interim)
    processed_dir = Path(args.out_processed)
    reports_dir   = Path(args.reports_dir)
    for d in [interim_dir, processed_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── En-tête ───────────────────────────────────────────────────────────────
    w = 58
    print(f"\n{'═'*w}")
    print("  ÉTAPE 2b — Couverture lexicale Wikipedia FR (v2)")
    print(f"{'═'*w}")

    # ── Chargement stats v1 (comparaison) ─────────────────────────────────────
    stats_v1: dict | None = None
    v1_path = Path(args.v1_stats)
    if v1_path.exists():
        stats_v1 = json.loads(v1_path.read_text(encoding="utf-8"))
        print(f"\n  Stats v1 chargées depuis {v1_path}")
    else:
        print(f"\n  (Pas de stats v1 trouvées — comparaison désactivée)")

    # ── 1. Chargement du lexique ───────────────────────────────────────────────
    print(f"\nChargement du lexique : {args.lexicon}")
    known = load_known_compare_keys(Path(args.lexicon))

    # ── 2. Export des fr_compare_key ──────────────────────────────────────────
    save_known_keys(known, processed_dir / "known_fr_compare_keys_train_valid.txt")

    # ── 3. Streaming Wikipedia + couverture ───────────────────────────────────
    records, articles_seen, sentences_extracted = stream_wikipedia(
        max_articles=args.max_articles,
        max_sentences=args.max_sentences,
        known=known,
    )

    if not records:
        print("Aucune phrase retenue.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(records)

    # ── 4. Sauvegarde CSV principal ────────────────────────────────────────────
    csv_path = interim_dir / "wiki_sentence_coverage_v2.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\n  → {csv_path}")

    # ── 5. Statistiques globales ──────────────────────────────────────────────
    stats, unknown_counter = compute_global_stats(
        df, articles_seen, sentences_extracted, known
    )
    print_stats(stats)

    # ── 6. Top mots inconnus ──────────────────────────────────────────────────
    top_unknown = unknown_counter.most_common(TOP_N_UNKNOWN)
    top_df = pd.DataFrame(top_unknown, columns=["token", "occurrences"])
    top_df.index += 1
    top_path = reports_dir / "wiki_top_unknown_tokens_v2.csv"
    top_df.to_csv(top_path, encoding="utf-8")
    print(f"\n  → {top_path}")

    print(f"\n  Top 20 mots inconnus (v2) :")
    for token, count in top_unknown[:20]:
        print(f"    {token:<30} {count:>5}")

    # ── 7. Diagnostic tokens inconnus ────────────────────────────────────────
    print("\nDiagnostic des tokens inconnus …")
    diag_df = build_unknown_diagnostics(top_unknown, Path(args.lexicon))
    diag_path = interim_dir / "unknown_token_diagnostics.csv"
    diag_df.to_csv(diag_path, index=False, encoding="utf-8")
    print(f"  → {diag_path}")

    type_counts = diag_df["likely_issue_type"].value_counts()
    print(f"\n  Répartition des {len(top_unknown)} tokens inconnus :")
    for issue_type, cnt in type_counts.items():
        print(f"    {issue_type:<30} {cnt:>4}")

    # ── 8. Exemples haute / basse couverture ─────────────────────────────────
    high_df = df[df["coverage_ratio"] >= HIGH_COV_THRESHOLD].nlargest(50, "coverage_ratio")
    low_df  = df[df["coverage_ratio"] <  LOW_COV_THRESHOLD ].nsmallest(50, "coverage_ratio")

    high_path = reports_dir / "wiki_sentence_examples_high_v2.csv"
    low_path  = reports_dir / "wiki_sentence_examples_low_v2.csv"
    high_df.to_csv(high_path, index=False, encoding="utf-8")
    low_df.to_csv(low_path,   index=False, encoding="utf-8")
    print(f"  → {high_path}")
    print(f"  → {low_path}")

    # ── 9. Rapport Markdown v2 ────────────────────────────────────────────────
    md_v2 = render_markdown_v2(stats, stats_v1, top_unknown, diag_df)
    md_path = reports_dir / "wiki_coverage_report_v2.md"
    md_path.write_text(md_v2, encoding="utf-8")
    print(f"  → {md_path}")

    # ── 10. JSON de stats v2 ─────────────────────────────────────────────────
    json_path = reports_dir / "wiki_coverage_stats_v2.json"
    json_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  → {json_path}")

    # ── 11. Rapport de normalisation ──────────────────────────────────────────
    norm_md = render_normalization_diagnostics(diag_df)
    norm_path = reports_dir / "normalization_diagnostics.md"
    norm_path.write_text(norm_md, encoding="utf-8")
    print(f"  → {norm_path}")

    # ── 12. Exemples console ─────────────────────────────────────────────────
    print_examples(df)

    # ── 13. Tests intégrés ───────────────────────────────────────────────────
    all_ok = run_tests(df)

    print(f"\n{'═'*w}")
    print(f"  Pipeline v2 terminé. Tests : {'TOUS OK' if all_ok else 'ECHECS DÉTECTÉS'}")
    print(f"{'═'*w}\n")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
