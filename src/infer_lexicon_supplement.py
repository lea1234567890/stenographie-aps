#!/usr/bin/env python3
"""
infer_lexicon_supplement.py — Étape 3b : inférence d'un supplément lexical strict.

Méthode :
  Pour un mot candidat W contenu dans une expression multi-mots du lexique :
    [W0, W1, …, W_{n-1}]  →  [S0, S1, …, S_{n-1}]
  On accepte le sténo S_pos de W si :
    - n_mots == n_unités sténo  (correspondance 1-pour-1)
    - tous les autres mots ont déjà un sténo connu à 1 unité
    - le sténo des autres mots correspond exactement aux positions attendues
  On n'accepte un mot dans le supplément strict que si :
    - au moins 3 preuves indépendantes (expressions différentes)
    - toutes les preuves donnent exactement la même unité sténo
    - aucun conflit concurrent

  L'algorithme est multi-passes :
    - Pass 0 : connu = entrées à 1 unité sténo du lexique canonique
    - Pass k  : connu += supplément strict accepté aux passes précédentes
    - Arrêt quand aucun nouveau mot n'est accepté

Usage :
    python src/infer_lexicon_supplement.py
"""

import csv
import json
import re
import sys
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LEXICON_CANONICAL  = ROOT / "data" / "processed" / "lexicon_canonical.csv"
UNRESOLVED_REPORT  = ROOT / "reports" / "unresolved_patterns.csv"
PROCESSED_DIR      = ROOT / "data" / "processed"
INTERIM_DIR        = ROOT / "data" / "interim"
REPORTS_DIR        = ROOT / "reports"

MIN_EVIDENCE       = 3    # preuves minimum pour le supplément strict
MAX_NGRAM_ENTRY    = 4    # entrées multi-mots jusqu'à 4 mots

# ── Chargement ────────────────────────────────────────────────────────────────


def load_lexicon_canonical(path: Path) -> tuple[dict, list]:
    """
    Retourne :
      single_unit : dict  fr_word → steno  (seulement si steno = 1 unité)
      multi_entries : list[dict]  pour les entrées 2-4 mots
    """
    single_unit: dict[str, str] = {}
    multi_entries: list[dict] = []

    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            n = int(row["fr_token_count"])
            steno = row["steno_canonical"]
            if n == 1 and " " not in steno:
                single_unit[row["fr_entry_normalized"]] = steno
            elif 2 <= n <= MAX_NGRAM_ENTRY:
                multi_entries.append(row)

    return single_unit, multi_entries


def load_candidates(path: Path, known_set: set[str]) -> list[tuple[str, int]]:
    """
    Charge les tokens non résolus fréquents.
    Filtre : mot simple (pas d'espace), purement alphabétique-français,
    pas déjà dans le lexique connu, au moins MIN_EVIDENCE occurrences.
    """
    _ALPHA_RE = re.compile(r"^[a-zàâäçéèêëîïôùûüÿæœ'\-]+$")
    candidates = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tok = row["token"]
            cnt = int(row["count"])
            if cnt < MIN_EVIDENCE:
                continue
            if " " in tok:
                continue
            if not _ALPHA_RE.match(tok):
                continue
            if tok in known_set:
                continue
            candidates.append((tok, cnt))
    return candidates


# ── Inférence ─────────────────────────────────────────────────────────────────


def infer_one_pass(
    candidates: list[tuple[str, int]],
    known: dict[str, str],
    multi_entries: list[dict],
) -> dict[str, dict]:
    """
    Une passe d'inférence.

    Pour chaque candidat, parcourt les entrées multi-mots qui le contiennent,
    vérifie les conditions strictes, collecte les preuves.

    Retourne un dict  fr_word → {steno, evidence, examples}
    pour les mots acceptés (>= MIN_EVIDENCE preuves, toutes cohérentes).
    """
    accepted: dict[str, dict] = {}
    candidate_words = {w for w, _ in candidates}

    for candidate, occ_count in candidates:
        evidence_ok: list[dict] = []   # preuves valides
        evidence_conflict: list[str] = []  # stenos contradictoires

        for row in multi_entries:
            words = row["fr_entry_normalized"].split()
            steno_units = row["steno_canonical"].split()

            if candidate not in words:
                continue

            # Condition 1 : même nombre de mots et d'unités sténo
            if len(words) != len(steno_units):
                continue

            pos = words.index(candidate)

            # Condition 2 : tous les autres mots ont un sténo 1-unité connu
            #               ET ce sténo correspond à la position attendue
            valid = True
            for i, w in enumerate(words):
                if i == pos:
                    continue
                if w not in known:
                    valid = False
                    break
                if steno_units[i] != known[w]:
                    valid = False
                    break

            if not valid:
                continue

            # Condition 3 : le sténo proposé est 1 unité (pas d'espace)
            proposed = steno_units[pos]
            if " " in proposed:
                continue

            evidence_ok.append({
                "entry":    row["fr_entry_normalized"],
                "steno":    row["steno_canonical"],
                "proposed": proposed,
            })

        if not evidence_ok:
            continue

        # Vérification de cohérence
        unique_stenos = set(e["proposed"] for e in evidence_ok)
        if len(unique_stenos) > 1:
            # Conflit → rejet
            continue

        proposed_steno = list(unique_stenos)[0]
        n_evidence = len(evidence_ok)
        examples = [e["entry"] for e in evidence_ok[:5]]

        if n_evidence >= MIN_EVIDENCE:
            accepted[candidate] = {
                "steno":      proposed_steno,
                "n_evidence": n_evidence,
                "occ_count":  occ_count,
                "examples":   examples,
            }

    return accepted


def run_multipass_inference(
    single_unit: dict[str, str],
    multi_entries: list[dict],
    candidates: list[tuple[str, int]],
) -> tuple[dict, list]:
    """
    Inférence multi-passes.

    Pass 0 : connu = single_unit
    Pass k : connu += supplément strict de la passe k-1
    Arrêt quand aucun nouveau mot n'est accepté.

    Retourne :
      all_accepted : dict  fr_word → info (toutes passes confondues)
      debug_rows   : list[dict] pour supplement_inference_debug.csv
    """
    known = dict(single_unit)  # copie de travail
    all_accepted: dict[str, dict] = {}
    debug_rows: list[dict] = []
    remaining_candidates = list(candidates)

    pass_num = 0
    while True:
        pass_num += 1
        # Candidats non encore acceptés
        still_missing = [(w, c) for w, c in remaining_candidates if w not in all_accepted]
        if not still_missing:
            break

        new_accepted = infer_one_pass(still_missing, known, multi_entries)
        if not new_accepted:
            break

        for word, info in new_accepted.items():
            info["pass"] = pass_num
            all_accepted[word] = info
            known[word] = info["steno"]  # disponible pour les passes suivantes
            for ex in info["examples"]:
                debug_rows.append({
                    "pass":       pass_num,
                    "fr_word":    word,
                    "steno":      info["steno"],
                    "n_evidence": info["n_evidence"],
                    "example_entry": ex,
                })

        print(f"  Pass {pass_num} : +{len(new_accepted)} mots acceptés "
              f"({', '.join(sorted(new_accepted.keys()))})")

    return all_accepted, debug_rows


# ── Construction du lexique augmenté ──────────────────────────────────────────


def build_augmented_lexicon(
    canonical_path: Path,
    supplement: dict[str, dict],
    out_path: Path,
) -> None:
    """Concatène le lexique canonique et le supplément strict."""
    rows = []
    with open(canonical_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)

    for word, info in supplement.items():
        rows.append({
            "fr_entry_normalized": word,
            "fr_token_count":      1,
            "steno_canonical":     info["steno"],
            "n_variants":          1,
            "total_frequency":     info["n_evidence"],
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["fr_entry_normalized", "fr_token_count", "steno_canonical",
                        "n_variants", "total_frequency"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"    lexicon_augmented.csv : {len(rows):,} entrées "
          f"(+{len(supplement)} du supplément) → {out_path}")


# ── Écriture des fichiers de sortie ───────────────────────────────────────────


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_supplement_candidates(
    candidates: list[tuple[str, int]],
    all_accepted: dict[str, dict],
    single_unit: dict[str, str],
    multi_entries: list[dict],
    known_after: dict[str, str],
) -> None:
    """Produit lexicon_supplement_candidates.csv (tous les candidats examinés)."""
    rows = []
    for word, occ in candidates:
        if word in all_accepted:
            info = all_accepted[word]
            rows.append({
                "fr_word":         word,
                "proposed_steno":  info["steno"],
                "evidence_count":  info["n_evidence"],
                "evidence_examples": " | ".join(info["examples"]),
                "confidence_level": "strict" if info["n_evidence"] >= MIN_EVIDENCE else "weak",
                "accepted_strict": True,
            })
        else:
            # Collecte minimale pour trace
            rows.append({
                "fr_word":         word,
                "proposed_steno":  "",
                "evidence_count":  0,
                "evidence_examples": "",
                "confidence_level": "insufficient",
                "accepted_strict": False,
            })

    write_csv(
        PROCESSED_DIR / "lexicon_supplement_candidates.csv",
        rows,
        ["fr_word", "proposed_steno", "evidence_count",
         "evidence_examples", "confidence_level", "accepted_strict"],
    )


def write_supplement_strict(all_accepted: dict[str, dict]) -> None:
    """Produit lexicon_supplement_strict.csv."""
    rows = [
        {
            "fr_word":      word,
            "steno_canonical": info["steno"],
            "evidence_count": info["n_evidence"],
            "accept_reason": (
                f"pass{info['pass']}: {info['n_evidence']} preuves cohérentes "
                f"({', '.join(info['examples'][:2])})"
            ),
        }
        for word, info in sorted(all_accepted.items(),
                                 key=lambda x: -x[1]["occ_count"])
    ]
    write_csv(
        PROCESSED_DIR / "lexicon_supplement_strict.csv",
        rows,
        ["fr_word", "steno_canonical", "evidence_count", "accept_reason"],
    )


def write_supplement_report(
    all_accepted: dict[str, dict],
    candidates: list[tuple[str, int]],
) -> None:
    """Produit reports/lexicon_supplement_report.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    n_candidates = len(candidates)
    n_accepted   = len(all_accepted)
    n_rejected   = n_candidates - n_accepted

    total_occ_recovered = sum(
        occ for w, occ in candidates if w in all_accepted
    )

    table_rows = "\n".join(
        f"| `{word}` | `{info['steno']}` | {info['n_evidence']} | "
        f"Pass {info['pass']} | {info['occ_count']} | "
        f"{', '.join(f'`{ex}`' for ex in info['examples'][:2])} |"
        for word, info in sorted(all_accepted.items(),
                                 key=lambda x: -x[1]["occ_count"])
    )

    md = f"""# Rapport du supplément lexical — Étape 3b

## 1. Vue d'ensemble

| Indicateur | Valeur |
|---|---|
| Candidats examinés | {n_candidates} |
| Mots acceptés (supplément strict) | **{n_accepted}** |
| Mots rejetés (preuves insuffisantes) | {n_rejected} |
| Occurrences récupérées (total) | {total_occ_recovered:,} |

## 2. Méthode d'inférence

- **Condition 1** : l'entrée multi-mots a autant d'unités sténo que de mots français
- **Condition 2** : tous les autres mots ont un sténo 1-unité connu et correspondant à la position
- **Condition 3** : le sténo proposé est lui-même 1 unité (pas d'espace)
- **Condition 4** : au moins `{MIN_EVIDENCE}` preuves indépendantes, toutes cohérentes
- **Algorithme** : multi-passes (les mots acceptés à la passe k alimentent la passe k+1)

## 3. Supplément strict accepté

| Mot | Sténo | Preuves | Passe | Occurrences | Exemples |
|---|---|---|---|---|---|
{table_rows}

## 4. Intégration

Les mots ci-dessus sont ajoutés au lexique canonique pour former `lexicon_augmented.csv`.
Seules les expressions multi-mots du lexique du prof servent de base d'inférence.
Aucune heuristique phonétique ou statistique n'est utilisée.
"""
    (REPORTS_DIR / "lexicon_supplement_report.md").write_text(md, encoding="utf-8")


# ── Point d'entrée ───────────────────────────────────────────────────────────


def main() -> None:
    print("=" * 60)
    print("Étape 3b — Inférence du supplément lexical strict")
    print("=" * 60)

    for p in (LEXICON_CANONICAL, UNRESOLVED_REPORT):
        if not p.exists():
            print(f"[ERREUR] Fichier introuvable : {p}")
            sys.exit(1)

    # Chargement
    print("[1] Chargement du lexique canonique…")
    single_unit, multi_entries = load_lexicon_canonical(LEXICON_CANONICAL)
    print(f"    Entrées 1-unité : {len(single_unit):,}")
    print(f"    Entrées multi-mots (2-4) : {len(multi_entries):,}")

    # Candidats
    print("[2] Chargement des candidats non résolus…")
    candidates = load_candidates(UNRESOLVED_REPORT, set(single_unit.keys()))
    print(f"    {len(candidates)} candidats")

    # Inférence multi-passes
    print("[3] Inférence multi-passes…")
    all_accepted, debug_rows = run_multipass_inference(
        single_unit, multi_entries, candidates
    )
    print(f"    Total accepté : {len(all_accepted)} mots")

    # Écriture des fichiers
    print("[4] Écriture des fichiers de sortie…")

    known_after = {**single_unit, **{w: info["steno"] for w, info in all_accepted.items()}}
    write_supplement_candidates(candidates, all_accepted, single_unit, multi_entries, known_after)
    write_supplement_strict(all_accepted)

    write_csv(
        INTERIM_DIR / "supplement_inference_debug.csv",
        debug_rows,
        ["pass", "fr_word", "steno", "n_evidence", "example_entry"],
    )

    # Lexique augmenté
    build_augmented_lexicon(
        LEXICON_CANONICAL,
        all_accepted,
        PROCESSED_DIR / "lexicon_augmented.csv",
    )

    # Rapport
    write_supplement_report(all_accepted, candidates)
    print(f"    Rapport → {REPORTS_DIR / 'lexicon_supplement_report.md'}")

    # Affichage résumé
    print("\n  10 exemples du supplément strict :")
    for word, info in sorted(all_accepted.items(), key=lambda x: -x[1]["occ_count"])[:10]:
        print(f"    {repr(word):20s} → {repr(info['steno']):12s} "
              f"({info['n_evidence']} preuves, passe {info['pass']})")
        for ex in info["examples"][:2]:
            print(f"               ex: {repr(ex)}")

    print("\n  10 candidats non acceptés (preuves insuffisantes) :")
    rejected = [(w, c) for w, c in candidates if w not in all_accepted]
    for word, cnt in rejected[:10]:
        print(f"    {repr(word):20s}  {cnt} occurrences  (rejeté)")

    print("=" * 60)
    print(f"Supplément strict : {len(all_accepted)} mots → lexicon_augmented.csv")
    print("Lancer ensuite : python src/build_paired_corpus_v2.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
