"""
sentence_utils_v2.py — Segmentation, filtrage et tokenisation de phrases françaises (v2).

Améliorations par rapport à la v1 :
- Normalisation explicite des apostrophes typographiques (U+2019 → U+0027).
- Tokeniseur avec classe de lettres françaises explicite (upper + lower) sans
  dépendre de re.IGNORECASE pour les caractères non-ASCII (ex. Ç, É, Œ…).
  Cela évite que « François » soit découpé en « fran » + « ois ».
- Filtres de phrases renforcés : rejet des lignes à barres verticales, doubles
  tirets, underscores, sauts de ligne internes, trop de majuscules internes.
"""

import re
import unicodedata

# ── Lettres françaises (explicites upper + lower) ─────────────────────────────

_LOWER = r"a-zàâäçéèêëîïôùûüÿæœ"
_UPPER = r"A-ZÀÂÄÇÉÈÊËÎÏÔÙÛÜŸÆŒ"
_LETTER = rf"[{_LOWER}{_UPPER}]"

# ── Normalisation ──────────────────────────────────────────────────────────────


def normalize_nfc(text: str) -> str:
    """Normalisation Unicode NFC."""
    return unicodedata.normalize("NFC", text)


def normalize_apostrophes(text: str) -> str:
    """
    Remplace l'apostrophe typographique U+2019 (') par l'apostrophe droite
    U+0027 ('), cohérent avec les fr_key du lexique.
    """
    return text.replace("\u2019", "'")


def make_compare_key(text: str) -> str:
    """
    Clé de comparaison (fr_compare_key) :
      1. NFC
      2. Normalisation apostrophes (U+2019 → U+0027)
      3. Strip
      4. Lowercase
      5. Compression des espaces internes
    Cohérent avec fr_key du lexique + correction apostrophes.
    """
    t = normalize_nfc(text)
    t = normalize_apostrophes(t)
    t = t.strip()
    t = t.lower()
    t = re.sub(r" +", " ", t)
    return t


# ── Tokeniseur v2 ──────────────────────────────────────────────────────────────

# Un token est :
#   - une séquence de lettres françaises (majuscules ou minuscules),
#   - éventuellement suivie d'un apostrophe (droit ou typographique) + lettres,
#   - et/ou d'un tiret + lettres.
# Exemples : « François », « aujourd'hui », « jean-pierre », « c'est-à-dire »
_TOKEN_RE_V2 = re.compile(
    rf"(?:{_LETTER}+(?:['\u2019]{_LETTER}+|-{_LETTER}+)*)"
)


def tokenize_v2(text: str) -> list[str]:
    """
    Tokenise une phrase en mots français.
    Retourne les tokens après make_compare_key (apostrophes normalisées,
    minuscules, NFC).
    """
    return [make_compare_key(m) for m in _TOKEN_RE_V2.findall(text)]


# ── Segmentation en phrases ────────────────────────────────────────────────────

_SENT_SPLIT = re.compile(
    rf"(?<=[.!?])\s+(?=[{_UPPER}])"
    r"|(?<=[.!?])\s*$"
    r"|\n{2,}"
)


def split_sentences(text: str) -> list[str]:
    """Segmente un texte en phrases (simple et robuste)."""
    raw = _SENT_SPLIT.split(text)
    return [s.strip() for s in raw if s.strip()]


# ── Filtres v2 ────────────────────────────────────────────────────────────────

_URL_RE      = re.compile(r"https?://\S+|www\.\S+")
_DIGIT_RE    = re.compile(r"\d")
_PIPE_RE     = re.compile(r"\|")
_DDASH_RE    = re.compile(r"--")
_UNDER_RE    = re.compile(r"_")
_NEWLINE_RE  = re.compile(r"\n")


def _internal_caps_ratio(tokens_raw: list[str]) -> float:
    """
    Proportion de tokens NON-initiaux commençant par une majuscule.
    Un ratio élevé signale une suite de noms propres ou une ligne de bibliographie.
    """
    if len(tokens_raw) <= 1:
        return 0.0
    internal = tokens_raw[1:]
    caps = sum(1 for t in internal if t and t[0].isupper())
    return caps / len(internal)


def is_valid_sentence_v2(
    sentence: str,
    tokens_lower: list[str],
    *,
    min_tokens: int = 5,
    max_tokens: int = 25,
    max_digit_ratio: float = 0.15,
    max_internal_caps_ratio: float = 0.50,
) -> bool:
    """
    Retourne True si la phrase passe tous les filtres v2.

    Filtres ajoutés par rapport à la v1 :
    - Rejet si présence de | (tableaux wikitext)
    - Rejet si présence de -- (listes, en-têtes)
    - Rejet si présence de _ (code, noms techniques)
    - Rejet si saut de ligne interne (phrase multi-lignes)
    - Rejet si ratio de majuscules internes > seuil (suites de noms propres)
    - Seuil chiffres abaissé de 20 % à 15 %
    """
    if not sentence:
        return False

    # Longueur
    if len(tokens_lower) < min_tokens or len(tokens_lower) > max_tokens:
        return False

    # Signaux de bruit structurel
    if _PIPE_RE.search(sentence):
        return False
    if _DDASH_RE.search(sentence):
        return False
    if _UNDER_RE.search(sentence):
        return False
    if _NEWLINE_RE.search(sentence):
        return False
    if _URL_RE.search(sentence):
        return False

    # Trop de chiffres
    if len(_DIGIT_RE.findall(sentence)) > max_digit_ratio * len(sentence):
        return False

    # Entièrement en majuscules
    letters = [c for c in sentence if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return False

    # Trop de majuscules internes
    tokens_raw = _TOKEN_RE_V2.findall(sentence)
    if _internal_caps_ratio(tokens_raw) > max_internal_caps_ratio:
        return False

    return True
