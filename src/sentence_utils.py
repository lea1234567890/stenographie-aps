"""
sentence_utils.py — Segmentation, filtrage et tokenisation de phrases françaises.
"""

import re
import unicodedata

# ── Normalisation légère (cohérente avec fr_key) ───────────────────────────────

def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def make_token_key(token: str) -> str:
    """Normalisation légère identique à fr_key : NFC + strip + lower + espaces compressés."""
    t = normalize_nfc(token)
    t = t.strip()
    t = t.lower()
    t = re.sub(r" +", " ", t)
    return t


# ── Segmentation en phrases ────────────────────────────────────────────────────

# Séparateurs de phrases : . ! ? suivi d'espace et majuscule, ou fin de texte.
# On coupe aussi sur \n\n (paragraphes).
_SENT_SPLIT = re.compile(
    r"(?<=[.!?])\s+(?=[A-ZÀÂÄÉÈÊËÎÏÔÙÛÜŸÆŒ])"
    r"|(?<=[.!?])\s*$"
    r"|\n{2,}"
)


def split_sentences(text: str) -> list[str]:
    """Segmente un texte en phrases de manière simple et robuste."""
    raw = _SENT_SPLIT.split(text)
    return [s.strip() for s in raw if s.strip()]


# ── Tokenisation compatible français ──────────────────────────────────────────

# Tokens : séquences de lettres (avec accents), apostrophes internes, tirets internes.
# Ex : "c'est", "jean-pierre", "être"
_TOKEN_RE = re.compile(
    r"[a-zàâäçéèêëîïôùûüÿæœ]"           # lettre minuscule (début), incl. ç
    r"(?:[a-zàâäçéèêëîïôùûüÿæœ''\-]*"   # suite : lettres, apostrophes, tirets
    r"[a-zàâäçéèêëîïôùûüÿæœ])?",        # doit finir par une lettre
    re.IGNORECASE
)


def tokenize(text: str) -> list[str]:
    """
    Tokenise une phrase en mots français.
    Retourne les tokens en minuscules NFC.
    """
    return [make_token_key(m) for m in _TOKEN_RE.findall(text)]


# ── Filtres de phrases ────────────────────────────────────────────────────────

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_DIGIT_RE = re.compile(r"\d")


def is_valid_sentence(sentence: str, tokens: list[str],
                      min_tokens: int = 5, max_tokens: int = 25) -> bool:
    """
    Retourne True si la phrase passe tous les filtres :
    - entre min_tokens et max_tokens tokens
    - pas d'URL
    - moins de 20 % de chiffres dans le texte brut
    - pas entièrement en majuscules
    - pas vide
    """
    if not sentence:
        return False
    if len(tokens) < min_tokens or len(tokens) > max_tokens:
        return False
    if _URL_RE.search(sentence):
        return False
    digit_count = len(_DIGIT_RE.findall(sentence))
    if digit_count > 0.20 * len(sentence):
        return False
    # Entièrement en majuscules : on regarde les lettres uniquement
    letters = [c for c in sentence if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return False
    return True
