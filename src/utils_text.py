"""
utils_text.py — Utilitaires de normalisation de texte pour le projet sténo.
"""

import re
import unicodedata


def normalize_nfc(text: str) -> str:
    """Normalise une chaîne en Unicode NFC."""
    return unicodedata.normalize("NFC", text)


def strip_text(text: str) -> str:
    """Supprime les espaces de début et de fin."""
    return text.strip()


def compress_spaces(text: str) -> str:
    """Compresse les espaces internes multiples en un seul espace."""
    return re.sub(r" +", " ", text)


def make_fr_key(text: str) -> str:
    """
    Clé de normalisation légère pour comparaison :
    - NFC
    - strip
    - lowercase
    - espaces internes compressés
    Les accents sont CONSERVÉS (pas de translittération).
    """
    t = normalize_nfc(text)
    t = strip_text(t)
    t = t.lower()
    t = compress_spaces(t)
    return t


def parse_line(line: str, line_number: int, source_file: str) -> dict | None:
    """
    Parse une ligne au format : texte_francais :: sequence_steno
    Retourne un dict ou None si la ligne est invalide.
    """
    # Séparateur canonique
    sep = " :: "
    if sep not in line:
        return None

    parts = line.split(sep, maxsplit=1)
    if len(parts) != 2:
        return None

    fr_raw, steno_raw = parts[0], parts[1]

    # Ignorer si l'une des parties est vide après strip
    if not fr_raw.strip() or not steno_raw.strip():
        return None

    fr_nfc = normalize_nfc(strip_text(fr_raw))
    steno_nfc = normalize_nfc(strip_text(steno_raw))
    fr_lower = fr_nfc.lower()
    fr_key = make_fr_key(fr_raw)

    return {
        "source_file": source_file,
        "line_number": line_number,
        "fr_raw": fr_raw,
        "steno_raw": steno_raw,
        "fr_nfc": fr_nfc,
        "steno_nfc": steno_nfc,
        "fr_lower": fr_lower,
        "fr_key": fr_key,
    }
