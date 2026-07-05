#!/usr/bin/env python3
"""
parse_steno_lexicon.py — Pipeline de parsing, nettoyage, normalisation et audit
de fichiers sténographiques français.

Usage :
    python src/parse_steno_lexicon.py
    python src/parse_steno_lexicon.py --data-dir data/raw --out-dir data/processed --reports-dir reports
"""

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

# Ajout du répertoire src au path pour import relatif
sys.path.insert(0, str(Path(__file__).parent))
from utils_text import parse_line

# ── Constantes ────────────────────────────────────────────────────────────────

FILES = {
    "train_valid": "train_valid.steno.txt",
    "test": "test.steno.txt",
}

SAMPLE_SIZE = 50
RANDOM_SEED = 42

# ── Parsing ───────────────────────────────────────────────────────────────────


def parse_file(filepath: Path) -> tuple[pd.DataFrame, int, int]:
    """
    Lit un fichier sténo et retourne :
      - DataFrame des lignes valides
      - nombre total de lignes lues
      - nombre de lignes ignorées (invalides)
    """
    records = []
    skipped = 0
    source_name = filepath.name

    with filepath.open(encoding="utf-8") as fh:
        for line_number, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\n")

            # Sauter les lignes totalement vides
            if not line.strip():
                skipped += 1
                continue

            result = parse_line(line, line_number, source_name)
            if result is None:
                skipped += 1
            else:
                records.append(result)

    total = len(records) + skipped
    df = pd.DataFrame(records, columns=[
        "source_file", "line_number",
        "fr_raw", "steno_raw",
        "fr_nfc", "steno_nfc",
        "fr_lower", "fr_key",
    ])
    return df, total, skipped


# ── Détection des doublons ────────────────────────────────────────────────────


def detect_duplicates(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Retourne trois DataFrames de doublons :
      - exact      : même (fr_key, steno_nfc)
      - fr_multi   : même fr_key → plusieurs steno_nfc différents
      - steno_multi: même steno_nfc → plusieurs fr_key différents
    """
    # Doublons exacts (fr_key + steno_nfc identiques)
    exact_mask = df.duplicated(subset=["fr_key", "steno_nfc"], keep=False)
    exact = df[exact_mask].copy()

    # Un même français → plusieurs sténos
    fr_counts = df.groupby("fr_key")["steno_nfc"].nunique()
    fr_multi_keys = fr_counts[fr_counts > 1].index
    fr_multi = df[df["fr_key"].isin(fr_multi_keys)].copy()

    # Un même sténo → plusieurs français
    steno_counts = df.groupby("steno_nfc")["fr_key"].nunique()
    steno_multi_keys = steno_counts[steno_counts > 1].index
    steno_multi = df[df["steno_nfc"].isin(steno_multi_keys)].copy()

    return {
        "exact": exact,
        "fr_multi": fr_multi,
        "steno_multi": steno_multi,
    }


# ── Rapport ───────────────────────────────────────────────────────────────────


def build_stats(label: str, df: pd.DataFrame, total_lines: int,
                skipped: int, dups: dict[str, pd.DataFrame]) -> dict:
    """Construit le dictionnaire de statistiques d'un fichier."""
    return {
        "label": label,
        "total_lines_read": total_lines,
        "valid_entries": len(df),
        "skipped_lines": skipped,
        "unique_fr_keys": df["fr_key"].nunique(),
        "unique_steno_nfc": df["steno_nfc"].nunique(),
        "exact_duplicate_rows": len(dups["exact"]),
        "fr_with_multiple_steno": dups["fr_multi"]["fr_key"].nunique(),
        "steno_with_multiple_fr": dups["steno_multi"]["steno_nfc"].nunique(),
    }


def render_markdown(stats_list: list[dict]) -> str:
    """Génère le rapport Markdown."""
    lines = ["# Rapport d'audit — Lexique sténographique", ""]
    lines.append(f"Date de génération : voir horodatage du fichier\n")

    for s in stats_list:
        lines += [
            f"## {s['label']}",
            "",
            f"| Métrique | Valeur |",
            f"|---|---|",
            f"| Lignes lues (total) | {s['total_lines_read']:,} |",
            f"| Entrées valides | {s['valid_entries']:,} |",
            f"| Lignes ignorées | {s['skipped_lines']:,} |",
            f"| Français uniques (fr_key) | {s['unique_fr_keys']:,} |",
            f"| Sténos uniques | {s['unique_steno_nfc']:,} |",
            f"| Lignes en doublon exact | {s['exact_duplicate_rows']:,} |",
            f"| Français → plusieurs sténos | {s['fr_with_multiple_steno']:,} |",
            f"| Sténo → plusieurs français | {s['steno_with_multiple_fr']:,} |",
            "",
        ]
    return "\n".join(lines)


# ── Tests intégrés ────────────────────────────────────────────────────────────


def run_tests(df: pd.DataFrame, label: str) -> bool:
    """
    Tests de cohérence du DataFrame.
    Retourne True si tous les tests passent.
    """
    print(f"\n{'─'*60}")
    print(f"  TESTS — {label}")
    print(f"{'─'*60}")

    all_ok = True

    # Test 1 : aucun fr_nfc vide
    empty_fr = df["fr_nfc"].eq("").sum()
    status = "OK" if empty_fr == 0 else f"ECHEC ({empty_fr} vides)"
    print(f"  [1] fr_nfc non vide ....................... {status}")
    if empty_fr > 0:
        all_ok = False

    # Test 2 : aucun steno_nfc vide
    empty_steno = df["steno_nfc"].eq("").sum()
    status = "OK" if empty_steno == 0 else f"ECHEC ({empty_steno} vides)"
    print(f"  [2] steno_nfc non vide .................... {status}")
    if empty_steno > 0:
        all_ok = False

    # Test 3 : pas d'espace parasite en début/fin dans fr_nfc et steno_nfc
    leading_trailing_fr = df["fr_nfc"].apply(
        lambda x: x != x.strip()
    ).sum()
    leading_trailing_steno = df["steno_nfc"].apply(
        lambda x: x != x.strip()
    ).sum()
    total_ws = leading_trailing_fr + leading_trailing_steno
    status = "OK" if total_ws == 0 else f"ECHEC ({total_ws} champs concernés)"
    print(f"  [3] Pas d'espace parasite début/fin ....... {status}")
    if total_ws > 0:
        all_ok = False

    # Test 4 : fr_key == make_fr_key(fr_nfc) (cohérence interne)
    from utils_text import make_fr_key
    mismatch = (df["fr_key"] != df["fr_nfc"].apply(make_fr_key)).sum()
    status = "OK" if mismatch == 0 else f"ECHEC ({mismatch} incohérences)"
    print(f"  [4] fr_key cohérent avec fr_nfc ........... {status}")
    if mismatch > 0:
        all_ok = False

    # 10 exemples valides aléatoires
    print(f"\n  10 exemples aléatoires (seed={RANDOM_SEED}) :")
    sample = df.sample(min(10, len(df)), random_state=RANDOM_SEED)
    for _, row in sample.iterrows():
        print(f"    L{row['line_number']:>7} | {row['fr_nfc']!r:<30} :: {row['steno_nfc']}")

    print(f"\n  Résultat global : {'TOUS OK' if all_ok else 'DES ERREURS ONT ÉTÉ DÉTECTÉES'}")
    return all_ok


# ── Affichage console ─────────────────────────────────────────────────────────


def print_stats(stats: dict) -> None:
    w = 50
    print(f"\n{'═'*w}")
    print(f"  {stats['label']}")
    print(f"{'═'*w}")
    print(f"  Lignes lues              : {stats['total_lines_read']:>10,}")
    print(f"  Entrées valides          : {stats['valid_entries']:>10,}")
    print(f"  Lignes ignorées          : {stats['skipped_lines']:>10,}")
    print(f"  Français uniques         : {stats['unique_fr_keys']:>10,}")
    print(f"  Sténos uniques           : {stats['unique_steno_nfc']:>10,}")
    print(f"  Doublons exacts (lignes) : {stats['exact_duplicate_rows']:>10,}")
    print(f"  FR → plusieurs sténos    : {stats['fr_with_multiple_steno']:>10,}")
    print(f"  Sténo → plusieurs FR     : {stats['steno_with_multiple_fr']:>10,}")
    print(f"{'─'*w}")


# ── Entrée principale ─────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline de parsing et d'audit de lexiques sténographiques."
    )
    parser.add_argument(
        "--data-dir", default="data/raw",
        help="Répertoire contenant les fichiers .steno.txt (défaut: data/raw)"
    )
    parser.add_argument(
        "--out-dir", default="data/processed",
        help="Répertoire de sortie pour les CSV (défaut: data/processed)"
    )
    parser.add_argument(
        "--reports-dir", default="reports",
        help="Répertoire de sortie pour les rapports (défaut: reports)"
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    reports_dir = Path(args.reports_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_stats = []
    all_ok = True

    for key, filename in FILES.items():
        filepath = data_dir / filename
        if not filepath.exists():
            print(f"[ATTENTION] Fichier introuvable : {filepath}", file=sys.stderr)
            continue

        label = f"Fichier : {filename}"
        print(f"\nTraitement de {filepath} …")

        # Parsing
        df, total_lines, skipped = parse_file(filepath)

        # Doublons
        dups = detect_duplicates(df)

        # Stats
        stats = build_stats(label, df, total_lines, skipped, dups)
        all_stats.append(stats)

        # Affichage console
        print_stats(stats)

        # Lexique principal (AUCUNE déduplication)
        lexicon_path = out_dir / f"lexicon_{key}.csv"
        df.to_csv(lexicon_path, index=False, encoding="utf-8")
        print(f"  → {lexicon_path}")

        # Fichier des doublons (union des trois types)
        dup_df = pd.concat([
            dups["exact"].assign(dup_type="exact"),
            dups["fr_multi"].assign(dup_type="fr_multi"),
            dups["steno_multi"].assign(dup_type="steno_multi"),
        ]).drop_duplicates().sort_values(["dup_type", "fr_key", "line_number"])
        dup_path = out_dir / f"duplicates_{key}.csv"
        dup_df.to_csv(dup_path, index=False, encoding="utf-8")
        print(f"  → {dup_path}")

        # Échantillon reproductible (~50 lignes)
        sample_df = df.sample(
            min(SAMPLE_SIZE, len(df)), random_state=RANDOM_SEED
        ).sort_values("line_number")
        sample_path = reports_dir / f"samples_{key}.csv"
        sample_df.to_csv(sample_path, index=False, encoding="utf-8")
        print(f"  → {sample_path}")

        # Tests intégrés
        ok = run_tests(df, label)
        all_ok = all_ok and ok

    # Rapport Markdown global
    md_path = reports_dir / "lexicon_report.md"
    md_path.write_text(render_markdown(all_stats), encoding="utf-8")
    print(f"\n  → {md_path}")

    # JSON de stats global
    json_path = reports_dir / "lexicon_stats.json"
    json_path.write_text(
        json.dumps(all_stats, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"  → {json_path}")

    print(f"\n{'═'*50}")
    print(f"  Pipeline terminé. Tests : {'TOUS OK' if all_ok else 'ECHECS DÉTECTÉS'}")
    print(f"{'═'*50}\n")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
