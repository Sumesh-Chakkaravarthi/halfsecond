"""Tamil–English bilingual extension parser & cohort isolation guard (Blueprint page 5).

Enforces strict separation from the primary English study:
  - Uses a dedicated multilingual recognizer tag
  - Maps romanized Tamil numerals co-defined with a fluent reviewer
  - Tracks ambiguous code-switches and reviewer discrepancies
  - Blocks accent-generalization claims from small sample sizes
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .natural_probe import TAMIL_ROMANIZED_HINTS, WORD_TO_INT

# Extended code-switched keyword synonyms
_TA_BOX_UNITS = ("boxes", "box", "petti", "pettigal")
_TA_GATE_WORDS = ("gate", "vaasal", "bay")


def parse_tamil_english_dispatch(transcript: str) -> Dict[str, Any]:
    """Parse fictional Tamil–English code-switched dispatch phrases cleanly."""
    norm = " ".join(re.sub(r"[^a-z0-9\s-]", " ", transcript.lower()).replace("-", " ").split())
    tokens = norm.split()

    def _to_val(tok: str) -> Optional[int]:
        if tok.isdigit():
            return int(tok)
        if tok in TAMIL_ROMANIZED_HINTS:
            return TAMIL_ROMANIZED_HINTS[tok]
        if tok in WORD_TO_INT:
            return WORD_TO_INT[tok]
        return None

    boxes_hits: List[int] = []
    gate_hits: List[int] = []
    tamil_tokens_seen: List[str] = []

    for i, tok in enumerate(tokens):
        if tok in TAMIL_ROMANIZED_HINTS or tok in ("petti", "pettigal", "vaasal", "anuppu", "kudu"):
            tamil_tokens_seen.append(tok)
        if tok in _TA_BOX_UNITS and i > 0:
            v = _to_val(tokens[i - 1])
            if v is not None:
                boxes_hits.append(v)
        if tok in _TA_GATE_WORDS and i + 1 < len(tokens):
            v = _to_val(tokens[i + 1])
            if v is not None:
                gate_hits.append(v)

    flags: List[str] = []
    if len(boxes_hits) != 1:
        flags.append("boxes_missing_or_ambiguous")
    if len(gate_hits) != 1:
        flags.append("gate_missing_or_ambiguous")
    if not tamil_tokens_seen:
        flags.append("english_only_phrase")

    return {
        "cohort": "BILINGUAL_EXTENSION_TA_EN",
        "transcript": transcript,
        "normalized": norm,
        "boxes": boxes_hits[0] if len(boxes_hits) == 1 else None,
        "gate": gate_hits[0] if len(gate_hits) == 1 else None,
        "tamil_tokens_detected": tamil_tokens_seen,
        "flags": flags,
        "requires_fluent_review": len(flags) > 0,
        "isolation_policy": (
            "Reported separately with a multilingual ASR backbone. Never pooled into "
            "the primary English benchmark; no accent claim permitted from a handful of voices."
        ),
    }


def get_bilingual_sample_phrases() -> List[Dict[str, Any]]:
    """Fictional code-switched test deck illustrating normalization edge cases."""
    return [
        {
            "id": "ta-en-01",
            "transcript": "Padhinanju boxes gate arubadhu ku anuppu",
            "expected_boxes": 15,
            "expected_gate": 60,
            "note": "Both target values spoken in Tamil; unit & label in English.",
        },
        {
            "id": "ta-en-02",
            "transcript": "Fifteen petti vaasal irubadhu",
            "expected_boxes": 15,
            "expected_gate": 20,
            "note": "Mixed English numeral with Tamil unit/gate markers.",
        },
        {
            "id": "ta-en-03",
            "transcript": "Gate padhinaaru needs muppadhu boxes",
            "expected_boxes": 30,
            "expected_gate": 16,
            "note": "Reversed field order defeating fixed-position shortcuts.",
        },
        {
            "id": "ta-en-04",
            "transcript": "Naappadhu boxes gate pathu anuppu",
            "expected_boxes": 40,
            "expected_gate": 10,
            "note": "Minimal pair check for Tamil 'naappadhu' (40) vs English 'fourteen'.",
        },
    ]
