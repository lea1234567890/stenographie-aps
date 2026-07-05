"""
conversion_utils.py — Utilitaires pour la conversion français → sténo (étape 3).

Fournit :
  - normalize_fr_target()     : normalisation de la cible française
  - build_canonical_lexicon() : construction du lexique canonique
  - convert_sentence_to_steno(): conversion longest-match gauche → droite
"""

import re
import sys
import unicodedata
import csv
from collections import defaultdict, Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sentence_utils_v2 import tokenize_v2  # même tokeniseur que l'étape 2b

# ── Jeu de caractères français ────────────────────────────────────────────────

_LOWER = r"a-zàâäçéèêëîïôùûüÿæœ"
_UPPER = r"A-ZÀÂÄÇÉÈÊËÎÏÔÙÛÜŸÆŒ"

# Caractères à conserver dans la cible française normalisée :
# lettres (avec accents), espace, apostrophe droite, tiret
_HEAVY_PUNCT_RE = re.compile(rf"[^{_LOWER}{_UPPER} '\-]")


# ── Normalisation de la cible française ───────────────────────────────────────


def normalize_fr_target(text: str) -> str:
    """
    Normalise la phrase française cible pour le corpus :
      1. Unicode NFC
      2. Apostrophe typographique U+2019 → apostrophe droite U+0027
      3. Minuscules
      4. Suppression de la ponctuation lourde (virgules, points, parenthèses…)
         en conservant : lettres, accents, apostrophes internes, tirets internes
      5. Compression des espaces multiples
      6. Nettoyage des apostrophes/tirets en tête et queue de chaîne

    Cette normalisation est intentionnellement agressive pour produire une cible
    propre et homogène destinée à l'entraînement du modèle seq2seq.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u2019", "'")
    text = text.lower()
    text = _HEAVY_PUNCT_RE.sub(" ", text)
    text = re.sub(r" +", " ", text).strip()
    # Supprimer les apostrophes/tirets isolés en début ou fin
    text = re.sub(r"^['\-\s]+|['\-\s]+$", "", text).strip()
    return text


# ── Construction du lexique canonique ─────────────────────────────────────────


def build_canonical_lexicon(
    lexicon_path: Path,
) -> tuple[dict[tuple[str, ...], str], list[dict]]:
    """
    Construit le lexique canonique depuis lexicon_train_valid.csv.

    Règle de sélection du sténo canonique pour un fr_key donné :
      1. Forme la plus fréquente dans le fichier source
      2. Si égalité : forme la plus courte (len)
      3. Si encore égalité : ordre alphabétique croissant

    Returns:
        lookup_dict  : dict  tuple(tokens_fr) → steno_canonique
        canonical_rows : list[dict] pour écrire lexicon_canonical.csv
    """
    # Comptage des occurrences (fr_key, steno_nfc)
    freq: dict[str, Counter] = defaultdict(Counter)

    with open(lexicon_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            fr_key = row["fr_key"].strip()
            steno  = row["steno_nfc"].strip()
            if fr_key and steno:
                freq[fr_key][steno] += 1

    lookup_dict: dict[tuple[str, ...], str] = {}
    canonical_rows: list[dict] = []

    for fr_key, steno_counts in freq.items():
        total_frequency = sum(steno_counts.values())

        # Tri déterministe : fréquence DESC, longueur ASC, alphabétique ASC
        canonical_steno = sorted(
            steno_counts.keys(),
            key=lambda s: (-steno_counts[s], len(s), s),
        )[0]

        # La clé de lookup = tuple des tokens (séparés par espace dans fr_key)
        tokens = tuple(fr_key.split())
        fr_token_count = len(tokens)
        n_variants = len(steno_counts)

        lookup_dict[tokens] = canonical_steno
        canonical_rows.append(
            {
                "fr_entry_normalized": fr_key,
                "fr_token_count": fr_token_count,
                "steno_canonical": canonical_steno,
                "n_variants": n_variants,
                "total_frequency": total_frequency,
            }
        )

    return lookup_dict, canonical_rows


# ── Conversion française → sténo (longest-match L→R) ────────────────────────


def convert_sentence_to_steno(
    tokens: list[str],
    lookup_dict: dict[tuple[str, ...], str],
    max_ngram: int = 6,
) -> tuple[list[str], int]:
    """
    Convertit une liste de tokens normalisés en séquence sténo.

    Stratégie : longest-match gauche → droite.
      - Essaie d'abord les n-grammes les plus longs (jusqu'à max_ngram)
      - Descend jusqu'au mot isolé (1-gramme)
      - Si aucune correspondance : marque le token comme <UNK:…>

    Returns:
        steno_units   : liste des unités sténo (une par correspondance trouvée)
        unknown_count : nombre de tokens non résolus
    """
    steno_units: list[str] = []
    unknown_count = 0
    i = 0
    n = len(tokens)

    while i < n:
        matched = False
        window = min(max_ngram, n - i)

        for length in range(window, 0, -1):
            candidate = tuple(tokens[i : i + length])
            if candidate in lookup_dict:
                steno_units.append(lookup_dict[candidate])
                i += length
                matched = True
                break

        if not matched:
            steno_units.append(f"<UNK:{tokens[i]}>")
            unknown_count += 1
            i += 1

    return steno_units, unknown_count
