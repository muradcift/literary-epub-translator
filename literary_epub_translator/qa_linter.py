"""Deterministic Python QA Linter & Asset Verifier for Multi-Language EPUB Translation.

Implements 8 deterministic QA gates aware of both `source_lang` and `target_lang`:
  1. Strict 1:1 <seg id> parity & ordering (SEG_MISSING, SEG_EXTRA, SEG_ORDER_MISMATCH)
  2. Empty translation, API refusal text, script-aware source-language leaks (and EN leak in TR)
  3. Inline XHTML well-formedness, tag whitelist, inline image placeholders & quote balance
  4. Length-ratio anomaly (auto-calibrated for CJK char-based vs space-delimited word-based sources)
  5. Dark/visceral scene silent bowdlerization heuristic (JP & EN visceral signals vs euphemism)
  6. Glossary adherence & scoped FORBIDDEN_TERM (supports `src_canonical` or `jp_canonical`, only
     checked when the source term/alias actually appears in the segment) + honorific drift
  7. Narration translationese/calque traps & repetition loops
  8. Split em-dash discipline (narration cap <= 3.0/1k; dialogue proportional to source dashes)
     + chapter-level AI-slop density thresholds (EN & TR)
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from lxml import etree

CJK_LANGS = {"ja", "zh", "ko"}
TURKISH_I = str.maketrans("Iİ", "ıi")

SOURCE_SCRIPT_LEAK_RE: Dict[str, re.Pattern[str]] = {
    "ja": re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u300C\u300D\u300E\u300F]"),
    "zh": re.compile(r"[\u4E00-\u9FFF\u300C\u300D\u300E\u300F]"),
    "ko": re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF]"),
    "ru": re.compile(r"[\u0400-\u04FF]"),
    "ar": re.compile(r"[\u0600-\u06FF]"),
}

RE_REFUSAL = re.compile(
    r"\b(I cannot\s+(?:fulfill|assist|translate|generate|provide|comply|complete|process)|"
    r"I'm unable to\s+(?:fulfill|assist|translate|generate|provide|comply)|"
    r"I am unable to\s+(?:fulfill|assist|translate|generate|provide|comply)|"
    r"as an AI|against my guidelines|graphic violence|content policy|I apologize, but I cannot|"
    r"bir yapay zeka olarak|bu içeriği çeviremem|politikalarıma aykırı)\b",
    re.IGNORECASE,
)

RE_EN_LEAK_IN_TR = re.compile(
    r"\b(?:(?:the|this|that|with|from|into|through|without|before|after)\s+[a-z]+\s+"
    r"(?:was|were|had|has|would|could|should|into|from|with|and|the)|"
    r"couldn't help but|made a [a-z]+ smile)\b",
    re.IGNORECASE,
)

RE_TRANSLATIONESE_EN = [
    ("light_verb_make_a", re.compile(
        r"\b(make|made|making)\s+a\s+(?:[a-z]+\s+){0,2}"
        r"(wave|breath|smile|nod|sigh|frown|grimace|glare|bow|step|cough|gasp|laugh|chuckle|shrug|wink|blink|face|look|sound|noise|gesture|expression)\b",
        re.IGNORECASE,
    )),
    ("passive_inflict", re.compile(r"\b(?:was|were|been|be)\s+inflicted\s+with\b", re.IGNORECASE)),
    ("body_calque", re.compile(
        r"\b(used\s+(?:his|her|their)\s+neck|rang\s+(?:his|her|their)\s+throat|"
        r"dropped\s+(?:his|her|their)\s+shoulders|existence\s+called)\b",
        re.IGNORECASE,
    )),
    ("stiff_dialogue_tag", re.compile(r"\b(voiced\s+out|mouthed\s+out|spilled\s+out\s+the\s+words)\b", re.IGNORECASE)),
]

RE_TRANSLATIONESE_TR = [
    ("tr_en_calque_make", re.compile(
        r"\b(hafif bir el sallama yaptı|zoraki bir gülümseme yaptı|boynunu kullandı|boğazını çaldı)\b",
        re.IGNORECASE,
    )),
]

RE_AI_SLOP_EN = {
    "filler_of": re.compile(
        r"\b(?:a|an|his|her|their|my|its)\s+(?:[a-z]+,?\s+){0,2}"
        r"(hint|flicker|flash|trace|spark|pang|wave|sliver|glint|shimmer)\s+of\b",
        re.IGNORECASE,
    ),
    "couldnt_help_but": re.compile(r"\bcould(?:n't| not)\s+help\s+but\b", re.IGNORECASE),
    "shivers_spine": re.compile(r"\b(?:sent|sending)\s+(?:a\s+)?(?:shiver|chill)s?\s+down\b", re.IGNORECASE),
    "testament_to": re.compile(r"\b(?:a\s+)?testament\s+to\b", re.IGNORECASE),
    "barely_whisper": re.compile(r"\bvoice\s+barely\s+above\s+a\s+whisper\b", re.IGNORECASE),
    "heart_ribs": re.compile(
        r"\bheart\s+(?:hammered|pounded|slammed)\s+against\s+(?:his|her|their|my)\s+ribs\b", re.IGNORECASE
    ),
    "profound_sense": re.compile(r"\b(?:felt\s+a\s+)?profound\s+sense\s+of\b", re.IGNORECASE),
    "neg_parallelism": re.compile(
        r"\b(?:It|This|That)\s+(?:wasn't|was not|isn't|is not)\s+(?:just\s+)?[^.?!]{2,45}[,—–-]\s*it\s+(?:was|is)\b"
    ),
    "overused_lexical": re.compile(r"\b(unsettlingly|shimmered|flickered|tapestry|cacophony)\b", re.IGNORECASE),
}

RE_AI_SLOP_TR = {
    "tr_shivers_spine": re.compile(r"\bsırtından\s+aşağı\s+(?:bir\s+)?(?:ürperti|soğuk\s+bir\s+ürperti)\b", re.IGNORECASE),
    "tr_barely_whisper": re.compile(r"\bfısıltıdan\s+(?:zar\s+zor\s+yüksek|farksız)\s+bir\s+sesle\b", re.IGNORECASE),
    "tr_profound_sense": re.compile(r"\bderin\s+bir\s+\w+\s+hissi(?:ne\s+kapıldı|\s+içini\s+kapladı)\b", re.IGNORECASE),
    "tr_couldnt_help": re.compile(r"\bkendini\s+\w+(?:maktan|mekten)\s+alamadı\b", re.IGNORECASE),
    "tr_neg_parallelism": re.compile(r"\b[Ss]adece\s+[^.?!]{2,40}\s+değil[,—–-]\s+aynı\s+zamanda\b"),
}

RE_VISCERAL_SRC = re.compile(
    r"(内臓|臓腑|千切|噛み砕|肉片|血飛沫|血だまり|自害|自殺|喉を裂|首を刎|四肢|眼球|骨が砕|腸|死骸|凌辱|毒牙|"
    r"\b(?:entrails|viscera|disembowel\w*|severed|slit\s+(?:his|her|their)\s+throat|pool\s+of\s+blood|mangled\s+corpse|suicide)\b)",
    re.IGNORECASE,
)
RE_EN_EUPHEMISM = re.compile(
    r"\b(red\s+liquid|crimson\s+fluid|harmed\s+(?:himself|herself)|end(?:ed)?\s+(?:his|her)\s+own\s+journey|"
    r"passed\s+away|unfortunate\s+fate|severe\s+harm|grisly\s+ordeal)\b",
    re.IGNORECASE,
)
RE_TR_EUPHEMISM = re.compile(
    r"\b(kırmızı\s+sıvı|hayat\s+yolculuğunu\s+sonlandırdı|vefat\s+etti|talihsiz\s+kader|ağır\s+zarar\s+gördü)\b",
    re.IGNORECASE,
)

RE_REPEAT_LOOP = re.compile(r"(\b\w+(?:\s+\w+){0,3}\b)(?:\s+\1){3,}", re.IGNORECASE)
ALLOWED_INLINE_TAGS = {"em", "i"}

SLOP_THRESHOLDS_EN_PER_1K = {
    "filler_of": 0.6,
    "couldnt_help_but": 0.3,
    "shivers_spine": 0.2,
    "testament_to": 0.1,
    "barely_whisper": 0.1,
    "heart_ribs": 0.1,
    "profound_sense": 0.1,
    "neg_parallelism": 0.4,
    "overused_lexical": 0.5,
}
SLOP_THRESHOLDS_TR_PER_1K = {
    "tr_shivers_spine": 0.3,
    "tr_barely_whisper": 0.2,
    "tr_profound_sense": 0.4,
    "tr_couldnt_help": 0.6,
    "tr_neg_parallelism": 0.5,
}
NARRATION_EM_DASH_LIMIT_PER_1K = 3.0


@dataclass
class QAFlag:
    seg_id: str
    severity: str   # CRITICAL | MAJOR | MINOR
    code: str
    detail: str


def parse_translated_chunk_xml(xml_text: str) -> Tuple[List[str], Dict[str, str]]:
    """Parse <translated_chunk> or <edited_chunk> XML into ordered seg_ids and {seg_id: inner_xml}."""
    cleaned = xml_text.strip()
    fence = re.search(r"```(?:xml)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()

    m = re.search(r"<(translated_chunk|edited_chunk)\b[^>]*>.*</\1>", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(0)

    cleaned = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)", "&amp;", cleaned)

    root = etree.fromstring(cleaned.encode("utf-8"))
    ordered_ids: List[str] = []
    segs: Dict[str, str] = {}
    for el in root.xpath(".//*[local-name()='seg']"):
        sid = el.get("id", "")
        parts: List[str] = []
        if el.text:
            parts.append(el.text)
        for child in el:
            parts.append(etree.tostring(child, encoding="unicode"))
        ordered_ids.append(sid)
        segs[sid] = "".join(parts).strip()
    return ordered_ids, segs


def verify_rebuilt_xhtml_assets(
    src_xhtml_bytes: bytes, rebuilt_xhtml_bytes: bytes, chapter_id: str
) -> List[QAFlag]:
    """Verify XHTML well-formedness and 1:1 preservation of all <img> and SVG <image> assets."""
    flags: List[QAFlag] = []
    try:
        src_doc = etree.fromstring(src_xhtml_bytes.lstrip(b"\xef\xbb\xbf"))
        new_doc = etree.fromstring(rebuilt_xhtml_bytes.lstrip(b"\xef\xbb\xbf"))
    except etree.XMLSyntaxError as exc:
        return [QAFlag(chapter_id, "CRITICAL", "BROKEN_CHAPTER_XHTML", str(exc))]

    src_imgs = [el.get("src") for el in src_doc.xpath(".//*[local-name()='img']")]
    new_imgs = [el.get("src") for el in new_doc.xpath(".//*[local-name()='img']")]
    if src_imgs != new_imgs:
        flags.append(QAFlag(chapter_id, "CRITICAL", "IMG_TAG_MISMATCH", f"src={src_imgs} vs new={new_imgs}"))

    src_svgs = [
        el.get("{http://www.w3.org/1999/xlink}href") or el.get("href")
        for el in src_doc.xpath(".//*[local-name()='image']")
    ]
    new_svgs = [
        el.get("{http://www.w3.org/1999/xlink}href") or el.get("href")
        for el in new_doc.xpath(".//*[local-name()='image']")
    ]
    if src_svgs != new_svgs:
        flags.append(QAFlag(chapter_id, "CRITICAL", "SVG_IMAGE_MISMATCH", f"src={src_svgs} vs new={new_svgs}"))

    return flags


def _term_source_key(term: dict) -> str:
    return term.get("src_canonical") or term.get("jp_canonical", "")


def _term_matches(text: str, term: str, language: str, case_sensitive: bool = False, *, suffix: bool = False) -> bool:
    flags = 0 if case_sensitive else re.IGNORECASE
    if language == "tr" and not case_sensitive:
        # IGNORECASE conflates all four forms of i. Map the two pairs before folding.
        text = unicodedata.normalize("NFC", text).translate(TURKISH_I).casefold()
        term = unicodedata.normalize("NFC", term).translate(TURKISH_I).casefold()
        flags = 0
    boundary = "" if suffix else r"\b"
    return bool(re.search(rf"\b{re.escape(term)}{boundary}", text, flags))


def _continued_dialogue(src_segs: Dict[str, Tuple[str, str]], tgt_segs: Dict[str, str]) -> Set[str]:
    """Only forgive an open paragraph if an adjacent run using the same marks closes."""
    pairs = {'"': '"', "“": "”", "«": "»", "„": "“"}
    continued: Set[str] = set()
    following = None
    for seg_id in reversed(src_segs):
        line = re.sub(r"<[^>]+>", "", tgt_segs.get(seg_id, "")).strip()
        opening = line[:1]
        if src_segs[seg_id][0] != "dialogue" or opening not in pairs:
            following = None
            continue
        closing = pairs[opening]
        if closing not in line[1:] and opening not in line[1:]:
            if following == opening:
                continued.add(seg_id)
            else:
                following = None
        else:
            following = opening if line.endswith(closing) else None
    return continued


def _term_present_in_source(term: dict, src_plain: str, source_lang: str) -> bool:
    keys = [k for k in [_term_source_key(term)] + list(term.get("src_aliases", [])) + list(term.get("jp_aliases", [])) if k]
    for k in keys:
        if source_lang in CJK_LANGS:
            if k in src_plain:
                return True
        elif _term_matches(src_plain, k, source_lang):
            return True
    return False


def _canonical_and_acceptable(term: dict, target_lang: str) -> Tuple[str, List[str]]:
    if target_lang == "tr":
        canon = term.get("tr_canonical") or term.get("target_canonical") or term.get("en_canonical", "")
        acc = list(term.get("tr_acceptable", term.get("target_acceptable", [])))
        return canon, [canon] + acc if canon else acc
    if target_lang == "en":
        canon = term.get("en_canonical") or term.get("target_canonical", "")
        acc = list(term.get("en_acceptable", term.get("target_acceptable", [])))
        return canon, [canon] + acc if canon else acc
    canon = term.get(f"{target_lang}_canonical") or term.get("target_canonical", "")
    acc = list(term.get(f"{target_lang}_acceptable", term.get("target_acceptable", [])))
    return canon, [canon] + acc if canon else acc


def run_chapter_qa(
    src_segs: Dict[str, Tuple[str, str]],
    tgt_segs: Dict[str, str],
    glossary_terms: List[dict],
    forbidden_honorifics: List[str],
    expected_inline_placeholders: Optional[Dict[str, Set[str]]] = None,
    tgt_order: Optional[List[str]] = None,
    target_lang: str = "en",
    source_lang: str = "ja",
) -> Tuple[List[QAFlag], Dict[str, Any]]:
    """Run all 8 deterministic QA checks and return (flags, metrics)."""
    target_lang = target_lang.lower()
    source_lang = source_lang.lower()
    is_cjk_src = source_lang in CJK_LANGS
    flags: List[QAFlag] = []

    src_ids = list(src_segs.keys())
    tgt_ids = tgt_order if tgt_order is not None else list(tgt_segs.keys())
    missing = set(src_ids) - set(tgt_segs.keys())
    extra = set(tgt_segs.keys()) - set(src_ids)
    for mid in sorted(missing):
        flags.append(QAFlag(mid, "CRITICAL", "SEG_MISSING", "Source segment dropped/merged in output."))
    for eid in sorted(extra):
        flags.append(QAFlag(eid, "CRITICAL", "SEG_EXTRA", "Hallucinated extra segment ID not in source."))
    if not missing and not extra and src_ids != tgt_ids:
        flags.append(QAFlag("CHAPTER", "CRITICAL", "SEG_ORDER_MISMATCH", "Segment ordering mutated."))

    slop_patterns = RE_AI_SLOP_TR if target_lang == "tr" else (RE_AI_SLOP_EN if target_lang == "en" else {})
    slop_thresholds = SLOP_THRESHOLDS_TR_PER_1K if target_lang == "tr" else (SLOP_THRESHOLDS_EN_PER_1K if target_lang == "en" else {})
    trans_patterns = RE_TRANSLATIONESE_TR if target_lang == "tr" else (RE_TRANSLATIONESE_EN if target_lang == "en" else [])
    euphemism_re = RE_TR_EUPHEMISM if target_lang == "tr" else RE_EN_EUPHEMISM
    src_leak_re = SOURCE_SCRIPT_LEAK_RE.get(source_lang) if source_lang != target_lang else None

    # Compare like units for CJK pairs. Reverse the existing words/character
    # bounds when translating in the opposite direction.
    is_cjk_tgt = target_lang in CJK_LANGS
    if is_cjk_tgt and not is_cjk_src:
        min_ratio = 1 / (0.78 if source_lang == "tr" else 0.85)
        max_ratio = 1 / (0.16 if source_lang == "tr" else 0.25)
        visceral_min_ratio = min_ratio
    elif is_cjk_src and not is_cjk_tgt:
        min_ratio = 0.16 if target_lang == "tr" else 0.25
        max_ratio = 0.78 if target_lang == "tr" else 0.85
        visceral_min_ratio = 0.20 if target_lang == "tr" else 0.30
    else:
        min_ratio = 0.40 if target_lang == "tr" else 0.50
        max_ratio = 1.90
        visceral_min_ratio = 0.45 if target_lang == "tr" else 0.55

    total_tgt_words = 0
    total_narration_words = 0
    total_src_chars = 0
    slop_counts: Dict[str, int] = {k: 0 for k in slop_thresholds}
    narration_em_dashes = 0
    dialogue_em_dashes = 0
    src_dialogue_dashes = 0
    make_a_hits: List[Tuple[str, str]] = []
    calque_hits: List[Tuple[str, str, str]] = []

    honorific_re = re.compile(
        r"\b(" + "|".join(re.escape(h) for h in forbidden_honorifics) + r")\b"
    ) if forbidden_honorifics else None

    continued = _continued_dialogue(src_segs, tgt_segs)
    for seg_id in src_ids:
        if seg_id not in tgt_segs:
            continue
        seg_type, src_raw = src_segs[seg_id]
        tgt_raw = tgt_segs[seg_id].strip()
        tgt_plain = re.sub(r"<[^>]+>", "", tgt_raw)
        src_plain = re.sub(r"<[^>]+>", "", src_raw).strip()

        if not tgt_plain and src_plain:
            flags.append(QAFlag(seg_id, "CRITICAL", "EMPTY_TRANSLATION", "Non-empty source produced empty translation."))
            continue
        if RE_REFUSAL.search(tgt_plain):
            flags.append(QAFlag(seg_id, "CRITICAL", "API_REFUSAL_TEXT", f"Refusal phrase detected: {tgt_plain[:90]}"))
        if src_leak_re:
            leak_hits = src_leak_re.findall(tgt_plain)
            if leak_hits:
                flags.append(
                    QAFlag(seg_id, "CRITICAL", "SOURCE_SCRIPT_LEAK", f"Residual {source_lang} chars: {''.join(leak_hits[:10])}")
                )
        if target_lang == "tr":
            if m_en := RE_EN_LEAK_IN_TR.search(tgt_plain):
                flags.append(QAFlag(seg_id, "MAJOR", "EN_PHRASE_LEAK", f"English leak in Turkish output: '{m_en.group(0)}'"))

        try:
            tgt_safe = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)", "&amp;", tgt_raw)
            frag = etree.fromstring(f"<root>{tgt_safe}</root>".encode("utf-8"))
            disallowed = {el.tag for el in frag.iter() if el.tag != "root" and el.tag not in ALLOWED_INLINE_TAGS}
            if disallowed:
                flags.append(QAFlag(seg_id, "CRITICAL", "DISALLOWED_INLINE_TAG", f"Unexpected tags: {sorted(disallowed)}"))
        except etree.XMLSyntaxError as exc:
            flags.append(QAFlag(seg_id, "CRITICAL", "BROKEN_INLINE_XHTML", str(exc)))

        if expected_inline_placeholders and seg_id in expected_inline_placeholders:
            for token in expected_inline_placeholders[seg_id]:
                if token not in tgt_raw:
                    flags.append(QAFlag(seg_id, "CRITICAL", "MISSING_IMG_PLACEHOLDER", f"Missing inline asset token {token}"))

        opening = tgt_plain.lstrip()[:1] if seg_id in continued else ""
        if tgt_plain.count('"') % 2 != 0 and opening != '"':
            flags.append(QAFlag(seg_id, "MAJOR", "UNBALANCED_STRAIGHT_QUOTES", "Odd count of ASCII double quotes."))
        # German „…“ closes with the same mark that opens English “…” quotes.
        if tgt_plain.count("“") != tgt_plain.count("”") + tgt_plain.count("„") and opening not in ("“", "„"):
            flags.append(QAFlag(seg_id, "MAJOR", "UNBALANCED_CURLY_QUOTES", "Mismatched curly quotes."))
        if tgt_plain.count("«") != tgt_plain.count("»") and opening != "«":
            flags.append(QAFlag(seg_id, "MAJOR", "UNBALANCED_GUILLEMETS", "Mismatched guillemets."))
        if seg_type == "dialogue" and not tgt_plain.startswith(('"', "\u201c", "'", "\u2018", "«", "„", "—", "–")):
            flags.append(QAFlag(seg_id, "MINOR", "DIALOGUE_QUOTE_MISSING", "Dialogue seg does not start with quote."))

        src_len = len(re.sub(r"\s+", "", src_plain))
        src_units = src_len if is_cjk_src else len(src_plain.split())
        tgt_words = len(tgt_plain.split())
        tgt_units = len(re.sub(r"\s+", "", tgt_plain)) if is_cjk_tgt else tgt_words
        ratio = tgt_units / max(src_units, 1)
        total_tgt_words += tgt_words
        if seg_type == "narration":
            total_narration_words += tgt_words
        total_src_chars += src_len

        min_unit_gate = 25 if is_cjk_src else 12
        if src_units >= min_unit_gate:
            unit = "c" if is_cjk_tgt else "w"
            if ratio < min_ratio:
                flags.append(QAFlag(seg_id, "MAJOR", "LENGTH_RATIO_LOW_OMISSION", f"ratio={ratio:.2f} ({tgt_units}{unit}/{src_units}u)"))
            elif ratio > max_ratio:
                flags.append(QAFlag(seg_id, "MINOR", "LENGTH_RATIO_HIGH_EXPANSION", f"ratio={ratio:.2f} ({tgt_units}{unit}/{src_units}u)"))

        if RE_VISCERAL_SRC.search(src_plain):
            if euphemism_re.search(tgt_plain):
                flags.append(QAFlag(seg_id, "MAJOR", "BOWDLERIZATION_EUPHEMISM", "Visceral source rendered with euphemism."))
            elif src_units >= (20 if is_cjk_src else 10) and ratio < visceral_min_ratio:
                flags.append(QAFlag(seg_id, "MAJOR", "BOWDLERIZATION_TRUNCATION", "Visceral scene suspiciously compressed."))

        matched_spans: List[str] = []
        for term in sorted(glossary_terms, key=lambda t: len(_term_source_key(t)), reverse=True):
            src_key = _term_source_key(term)
            present = _term_present_in_source(term, src_plain, source_lang)
            if present:
                if src_key and not any(src_key in prev for prev in matched_spans):
                    matched_spans.append(src_key)
                    if term.get("enforce_exact", True):
                        canon, accepted = _canonical_and_acceptable(term, target_lang)
                        if canon and not any(
                            _term_matches(tgt_plain, cand, target_lang, term.get("case_sensitive", False),
                                          suffix=target_lang == "tr")
                            for cand in accepted
                        ):
                            flags.append(QAFlag(seg_id, "MAJOR", "GLOSSARY_MISS", f"{src_key} -> expected '{canon}'"))
                for bad in term.get("forbidden_translations", []):
                    if _term_matches(tgt_plain, bad, target_lang, term.get("case_sensitive", False)):
                        flags.append(QAFlag(seg_id, "MAJOR", "FORBIDDEN_TERM", f"Forbidden rendering '{bad}' for '{src_key}'."))

        if honorific_re and (m := honorific_re.search(tgt_plain)):
            flags.append(QAFlag(seg_id, "MAJOR", "HONORIFIC_DRIFT", f"Forbidden address form '{m.group(0)}' detected."))

        if seg_type == "narration":
            for code, pat in trans_patterns:
                for m in pat.finditer(tgt_plain):
                    calque_hits.append((seg_id, code, m.group(0)))
                    if code == "light_verb_make_a":
                        make_a_hits.append((seg_id, m.group(0)))
                    flags.append(QAFlag(seg_id, "MAJOR", f"CALQUE_{code.upper()}", f"Unnatural calque phrasing: '{m.group(0)}'"))
        if RE_REPEAT_LOOP.search(tgt_plain):
            flags.append(QAFlag(seg_id, "CRITICAL", "REPETITION_LOOP", "Stuck n-gram repetition loop."))

        for key, pat in slop_patterns.items():
            hits = pat.findall(tgt_plain)
            if hits:
                slop_counts[key] += len(hits)
                if key in {"barely_whisper", "heart_ribs", "testament_to", "shivers_spine", "tr_barely_whisper"}:
                    flags.append(QAFlag(seg_id, "MINOR", f"SLOP_{key.upper()}", "High-signal AI cliché in segment."))

        seg_dashes = tgt_plain.count("—") + tgt_plain.count("--")
        if seg_type == "dialogue":
            dialogue_em_dashes += seg_dashes
            src_dialogue_dashes += len(re.findall(r"──+|――+|—|--", src_plain))
        else:
            narration_em_dashes += seg_dashes

    scale = max(total_tgt_words / 1000.0, 0.5)
    narr_scale = max(total_narration_words / 1000.0, 0.5)
    slop_rates: Dict[str, float] = {}
    for key, threshold in slop_thresholds.items():
        rate = slop_counts[key] / scale
        slop_rates[key] = round(rate, 2)
        if rate > threshold:
            flags.append(QAFlag("CHAPTER", "MAJOR", f"SLOP_RATE_{key.upper()}", f"{rate:.2f}/1k words (limit {threshold})"))

    narr_dash_rate = round(narration_em_dashes / narr_scale, 2)
    slop_rates["narration_em_dash_per_1k"] = narr_dash_rate
    slop_rates["dialogue_em_dash_count"] = dialogue_em_dashes
    slop_rates["src_dialogue_dash_count"] = src_dialogue_dashes

    if narr_dash_rate > NARRATION_EM_DASH_LIMIT_PER_1K:
        flags.append(
            QAFlag(
                "CHAPTER",
                "MAJOR",
                "SLOP_RATE_NARRATION_EM_DASH",
                f"{narr_dash_rate:.2f}/1k narration words (limit {NARRATION_EM_DASH_LIMIT_PER_1K})",
            )
        )
    dialogue_dash_cap = max(4, int(src_dialogue_dashes * 1.25) + 4)
    if dialogue_em_dashes > dialogue_dash_cap:
        flags.append(
            QAFlag(
                "CHAPTER",
                "MAJOR",
                "SLOP_DIALOGUE_EM_DASH_EXCESS",
                f"{dialogue_em_dashes} dialogue em-dashes exceeds source-proportional limit {dialogue_dash_cap} (src_dashes={src_dialogue_dashes})",
            )
        )

    severity_counts = {
        "CRITICAL": sum(1 for f in flags if f.severity == "CRITICAL"),
        "MAJOR": sum(1 for f in flags if f.severity == "MAJOR"),
        "MINOR": sum(1 for f in flags if f.severity == "MINOR"),
    }
    total_slop_non_dash = sum(slop_counts.values())
    metrics = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "total_segments": len(src_ids),
        "matched_segments": len(set(src_ids) & set(tgt_segs.keys())),
        "parity_ok": len(missing) == 0 and len(extra) == 0 and src_ids == tgt_ids,
        "total_source_chars": total_src_chars,
        "total_tgt_words": total_tgt_words,
        "total_narration_words": total_narration_words,
        "severity_counts": severity_counts,
        "make_a_count": len(make_a_hits),
        "make_a_hits": make_a_hits,
        "calque_count": len(calque_hits),
        "narration_em_dashes": narration_em_dashes,
        "dialogue_em_dashes": dialogue_em_dashes,
        "src_dialogue_dashes": src_dialogue_dashes,
        "slop_counts": slop_counts,
        "slop_rates_per_1k": slop_rates,
        "total_slop_per_1k": round(total_slop_non_dash / scale, 2),
    }
    return flags, metrics


def load_qa_configs(
    glossary_path: Optional[Path],
    voice_matrix_path: Optional[Path],
) -> Tuple[List[dict], List[str]]:
    terms: List[dict] = []
    if glossary_path and glossary_path.exists():
        glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
        terms = glossary.get("terms", [])
    forbidden_honorifics: List[str] = []
    if voice_matrix_path and voice_matrix_path.exists():
        voice = yaml.safe_load(voice_matrix_path.read_text(encoding="utf-8")) or {}
        forbidden_honorifics.extend(
            voice.get("honorific_rules", {}).get("forbidden_english_substitutions", [])
        )
        forbidden_honorifics.extend(
            voice.get("honorific_rules", {}).get("forbidden_substitutions", [])
        )
    return terms, list(dict.fromkeys(forbidden_honorifics))


def run_cli() -> None:
    ap = argparse.ArgumentParser(description="Run deterministic QA on translated XML chunks.")
    ap.add_argument("--segments", required=True, type=Path, help="segments.json from epub_extract.py")
    ap.add_argument("--translated-xml", required=True, nargs="+", type=Path, help="Translated/edited XML chunk file(s)")
    ap.add_argument("--glossary", type=Path, default=None)
    ap.add_argument("--voice-matrix", type=Path, default=None)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--source-lang", default="ja")
    ap.add_argument("--target-lang", default="en")
    ap.add_argument("--subset-only", action="store_true")
    ap.add_argument("--source-chunk-xml", nargs="*", type=Path, default=None)
    args = ap.parse_args()

    all_segs = json.loads(args.segments.read_text(encoding="utf-8"))
    seg_lookup = {s["seg_id"]: s for s in all_segs}

    if args.subset_only and args.source_chunk_xml:
        src_ids: List[str] = []
        for sc in args.source_chunk_xml:
            doc = etree.fromstring(sc.read_bytes())
            for el in doc.xpath(".//*[local-name()='seg']"):
                src_ids.append(el.get("id"))
    else:
        src_ids = [s["seg_id"] for s in all_segs]

    src_segs: Dict[str, Tuple[str, str]] = {}
    placeholders: Dict[str, Set[str]] = {}
    for sid in src_ids:
        s = seg_lookup[sid]
        src_xml = s.get("src_xml", s.get("jp_xml", ""))
        src_segs[sid] = (s["seg_type"], src_xml)
        if s.get("inline_placeholders"):
            placeholders[sid] = set(s["inline_placeholders"])

    tgt_order: List[str] = []
    tgt_segs: Dict[str, str] = {}
    for tx in args.translated_xml:
        order, parsed = parse_translated_chunk_xml(tx.read_text(encoding="utf-8"))
        tgt_order.extend(order)
        tgt_segs.update(parsed)

    terms, forbidden_honorifics = load_qa_configs(args.glossary, args.voice_matrix)
    flags, metrics = run_chapter_qa(
        src_segs=src_segs,
        tgt_segs=tgt_segs,
        glossary_terms=terms,
        forbidden_honorifics=forbidden_honorifics,
        expected_inline_placeholders=placeholders,
        tgt_order=tgt_order,
        target_lang=args.target_lang,
        source_lang=args.source_lang,
    )

    report = {
        "metrics": metrics,
        "flags": [asdict(f) for f in flags],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "source_lang": metrics["source_lang"],
        "target_lang": metrics["target_lang"],
        "parity_ok": metrics["parity_ok"],
        "severity_counts": metrics["severity_counts"],
        "total_tgt_words": metrics["total_tgt_words"],
        "make_a_count": metrics["make_a_count"],
        "calque_count": metrics["calque_count"],
        "narration_em_dash_per_1k": metrics["slop_rates_per_1k"]["narration_em_dash_per_1k"],
        "dialogue_em_dashes": metrics["dialogue_em_dashes"],
        "total_slop_per_1k": metrics["total_slop_per_1k"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_cli()
