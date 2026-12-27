"""Prompt Assembler with Strict Prefix-Cache Discipline & Source-Language Adaptation.

Assembles:
  - Pass 1 (Draft Translator, any source_lang -> target_lang)
  - Pass 2 (Bilingual Literary Editor)
  - Surgical Human-Draft Editor (source-verified preservation-first edit pass)

Static prefix (constitution + source-language craft notes + sorted glossary + voice_matrix)
is frozen above `<!-- === END CACHE BREAKPOINT === -->` so provider prompt caching reuses it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

LANG_NAMES_EN: Dict[str, str] = {
    "ja": "Japanese",
    "en": "English",
    "tr": "Turkish",
    "zh": "Chinese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "ru": "Russian",
    "it": "Italian",
    "pt": "Portuguese",
    "ar": "Arabic",
}

LANG_NAMES_TR: Dict[str, str] = {
    "ja": "Japonca",
    "en": "İngilizce",
    "tr": "Türkçe",
    "zh": "Çince",
    "ko": "Korece",
    "de": "Almanca",
    "fr": "Fransızca",
    "es": "İspanyolca",
    "ru": "Rusça",
    "it": "İtalyanca",
    "pt": "Portekizce",
    "ar": "Arapça",
}


def _lang_name(code: str, ui_lang: str) -> str:
    c = code.lower()
    table = LANG_NAMES_TR if ui_lang == "tr" else LANG_NAMES_EN
    return table.get(c, code.upper())


def _source_craft_notes(source_lang: str, target_lang: str) -> str:
    s = source_lang.lower()
    t = target_lang.lower()
    if s == "ja" and t == "tr":
        return (
            "DOĞRUDAN JAPONCA -> TÜRKÇE DİL KURALI: İngilizce üzerinden düşünme; doğrudan Japoncanın SOV sözdizimi, "
            "eklemeli yapısı ve özne düşürme (pro-drop) ekonomisinden doğal Türkçeye geç. <ateji base='X' reading='Y'/> "
            "etiketlerinde her iki anlam katmanını dipnotsuz yansıt; <em-dot> vurgularını <em> yap; yakuwarigo ve "
            "onur eklerini <voice_matrix> doğrultusunda doğal biçimde koru."
        )
    if s == "ja":
        return (
            "JAPANESE SOURCE CRAFT: Handle <ateji base='X' reading='Y'/> by integrating both the kanji/visual layer and "
            "spoken reading naturally without footnote clutter; convert <em-dot> to <em> italics; capture speaker "
            "yakuwarigo and honorifics organically without robotic verbal-tic over-tagging."
        )
    if s in {"zh", "ko"} and t == "tr":
        return (
            "DOĞU ASYA KAYNAK DİL NOTU: İngilizce ara çeviri kalıplarına düşmeden doğrudan kaynak metinden doğal "
            "Türkçeye çevir; hitap, nezaket düzeyi ve terim tutarlılığını koru."
        )
    if t == "tr":
        return (
            "KAYNAK -> TÜRKÇE DİL NOTU: Kaynak dilin sözdizimini birebir kopyalama (çeviri kokusu bırakma); "
            "Türkçenin doğal cümle akışı, eklemeli fiil ekonomisi ve yaşayan deyimleriyle çevir."
        )
    return (
        "SOURCE CRAFT: Preserve authorial voice, subtext, cultural nuance, and sentence rhythm without literal "
        "calques or syntactic stiffness in the target language."
    )


def _format_frozen_glossary(glossary_path: Optional[Path]) -> str:
    if not glossary_path or not glossary_path.exists():
        return json.dumps({"terms": []}, indent=2)
    data = json.loads(glossary_path.read_text(encoding="utf-8"))
    data["terms"] = sorted(
        data.get("terms", []),
        key=lambda t: t.get("id", t.get("src_canonical", t.get("jp_canonical", ""))),
    )
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)


def _format_voice_matrix(voice_matrix_path: Optional[Path]) -> str:
    if not voice_matrix_path or not voice_matrix_path.exists():
        return "characters: []"
    return voice_matrix_path.read_text(encoding="utf-8").strip()


def _format_overlap(overlap_pairs: List[Tuple[str, str, str]]) -> str:
    """Format last 3-5 (seg_id, src_xml, tgt_xml) pairs as readonly context."""
    if not overlap_pairs:
        return "  <!-- First chunk of chapter: no prior segments -->"
    lines: List[str] = []
    for seg_id, src_xml, tgt_xml in overlap_pairs:
        lines.append(f'  <pair seg_id="{escape(seg_id)}">')
        lines.append(f"    <src>{src_xml}</src>")
        lines.append(f"    <tgt>{tgt_xml}</tgt>")
        lines.append("  </pair>")
    return "\n".join(lines)


def _apply_common_tokens(
    tpl: str,
    source_lang: str,
    target_lang: str,
    glossary_path: Optional[Path],
    voice_matrix_path: Optional[Path],
    rolling_state: dict,
    overlap_pairs: List[Tuple[str, str, str]],
    source_chunk_xml: str,
) -> str:
    ui = "tr" if target_lang.lower() == "tr" else "en"
    out = tpl
    out = out.replace("{{SOURCE_LANGUAGE}}", _lang_name(source_lang, ui))
    out = out.replace("{{TARGET_LANGUAGE}}", _lang_name(target_lang, ui))
    out = out.replace("{{SOURCE_CRAFT_NOTES}}", _source_craft_notes(source_lang, target_lang))
    out = out.replace("{{FROZEN_SORTED_GLOSSARY_JSON}}", _format_frozen_glossary(glossary_path))
    out = out.replace("{{FROZEN_SORTED_VOICE_MATRIX_YAML}}", _format_voice_matrix(voice_matrix_path))
    out = out.replace("{{ROLLING_STATE_JSON}}", json.dumps(rolling_state, ensure_ascii=False, indent=2))
    out = out.replace("{{LAST_3_TO_5_SEG_PAIRS}}", _format_overlap(overlap_pairs))
    out = out.replace("{{SOURCE_CHUNK_XML}}", source_chunk_xml.strip())
    return out


def build_pass1_prompt(
    template_path: Path,
    glossary_path: Optional[Path],
    voice_matrix_path: Optional[Path],
    rolling_state: dict,
    source_chunk_xml: str,
    overlap_pairs: List[Tuple[str, str, str]],
    source_lang: str = "ja",
    target_lang: str = "en",
) -> str:
    tpl = template_path.read_text(encoding="utf-8")
    return _apply_common_tokens(
        tpl, source_lang, target_lang, glossary_path, voice_matrix_path, rolling_state, overlap_pairs, source_chunk_xml
    )


def build_pass2_prompt(
    template_path: Path,
    glossary_path: Optional[Path],
    voice_matrix_path: Optional[Path],
    rolling_state: dict,
    qa_flags: List[dict],
    source_chunk_xml: str,
    draft_chunk_xml: str,
    overlap_pairs: Optional[List[Tuple[str, str, str]]] = None,
    source_lang: str = "ja",
    target_lang: str = "en",
) -> str:
    tpl = template_path.read_text(encoding="utf-8")
    out = _apply_common_tokens(
        tpl, source_lang, target_lang, glossary_path, voice_matrix_path, rolling_state, overlap_pairs or [], source_chunk_xml
    )
    out = out.replace("{{DETERMINISTIC_PYTHON_QA_FLAGS_JSON}}", json.dumps(qa_flags, ensure_ascii=False, indent=2))
    out = out.replace("{{DRAFT_CHUNK_XML}}", draft_chunk_xml.strip())
    return out


def build_surgical_edit_prompt(
    template_path: Path,
    glossary_path: Optional[Path],
    voice_matrix_path: Optional[Path],
    rolling_state: dict,
    source_chunk_xml: str,
    human_draft_text: str,
    overlap_pairs: Optional[List[Tuple[str, str, str]]] = None,
    source_lang: str = "ja",
    target_lang: str = "en",
) -> str:
    """Assemble a preservation-first source-verified surgical edit prompt over an existing human draft."""
    tpl = template_path.read_text(encoding="utf-8")
    out = _apply_common_tokens(
        tpl, source_lang, target_lang, glossary_path, voice_matrix_path, rolling_state, overlap_pairs or [], source_chunk_xml
    )
    out = out.replace("{{HUMAN_DRAFT_TEXT}}", human_draft_text.strip())
    return out
