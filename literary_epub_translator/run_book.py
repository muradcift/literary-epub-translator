"""Single-Command CLI Multi-Language Literary EPUB Translator & Surgical Editor.

Works with any EPUB (any source language via `--source-lang auto|ja|en|zh|ko|...`,
horizontal LTR or vertical-RL `vrtl`, novels, light novels, web novels, non-fiction)
with zero required config files (`--glossary` and `--voice-matrix` are optional).

Supports two core modes:
  1. `translate` (default): 2-pass literary translation (Pass 1 -> QA Gate 1 -> Pass 2 -> QA Gate 2)
  2. `surgical-edit`: Preservation-first source-verified surgical edit over an existing
     human translation, respecting coherent intentional human localization choices and
     emitting an auditable `<edit_log>`.

Utility commands:
  - `--list-parts`: inspect any EPUB's spine, language, layout, and block counts
  - `--init-config <dir>`: copy starter `glossary.json` and `voice_matrix.yaml` templates
  - `--export-md <path>`: also export clean Markdown prose alongside the rebuilt EPUB
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shutil
import urllib.request
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

from lxml import etree

from literary_epub_translator.epub_extract import (
    detect_epub_language,
    extract_parts,
    find_text_blocks,
    normalize_lang_code,
    parse_xhtml_bytes,
)
from literary_epub_translator.epub_rebuild import discover_opf_path, export_markdown, rebuild_epub
from literary_epub_translator.prompt_builder import (
    build_pass1_prompt,
    build_pass2_prompt,
    build_surgical_edit_prompt,
)
from literary_epub_translator.qa_linter import load_qa_configs, parse_translated_chunk_xml, run_chapter_qa

ROOT = Path(__file__).resolve().parent.parent
CACHE_BREAKPOINT = "<!-- === END CACHE BREAKPOINT === -->"


def split_prefix_suffix(assembled_prompt: str) -> Tuple[str, str]:
    """Split assembled XML prompt into frozen cacheable system prefix and dynamic user suffix."""
    if CACHE_BREAKPOINT in assembled_prompt:
        prefix, suffix = assembled_prompt.split(CACHE_BREAKPOINT, 1)
        return prefix.strip(), suffix.strip()
    return "", assembled_prompt.strip()


def init_config_dir(target_dir: Path, force: bool = False) -> Dict[str, Any]:
    """Copy starter glossary.json and voice_matrix.yaml templates into target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = ROOT / "examples"
    mapping = [
        (examples_dir / "glossary.example.json", target_dir / "glossary.json"),
        (examples_dir / "voice_matrix.example.yaml", target_dir / "voice_matrix.yaml"),
    ]
    created: List[str] = []
    skipped: List[str] = []
    for src, dst in mapping:
        if not src.exists():
            raise FileNotFoundError(f"Starter template not found: {src}")
        if dst.exists() and not force:
            skipped.append(str(dst))
            continue
        shutil.copyfile(src, dst)
        created.append(str(dst))
    return {"target_dir": str(target_dir), "created": created, "skipped": skipped}


def _http_post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int = 300) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LLMClient:
    """Provider-agnostic LLM client supporting openai-compatible, gemini, anthropic, and mock."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        target_lang: str = "en",
    ) -> None:
        self.provider = provider.lower()
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.target_lang = target_lang.lower()

    def complete(self, system_prefix: str, user_suffix: str, temperature: float = 0.2) -> str:
        if self.provider == "mock":
            return self._mock_complete(user_suffix)
        if self.provider == "openai":
            return self._call_openai(system_prefix, user_suffix, temperature)
        if self.provider == "gemini":
            return self._call_gemini(system_prefix, user_suffix, temperature)
        if self.provider == "anthropic":
            return self._call_anthropic(system_prefix, user_suffix, temperature)
        raise ValueError(f"Unsupported provider: {self.provider}")

    def _mock_complete(self, user_suffix: str) -> str:
        """Deterministic dry-run translator/editor preserving 1:1 <seg id> parity."""
        is_edit = "<draft_chunk" in user_suffix or "<human_draft" in user_suffix
        is_surgical = "<human_draft" in user_suffix
        tag = "edited_chunk" if is_edit else "translated_chunk"
        m = re.search(r"<source_chunk\b[^>]*>.*?</source_chunk>", user_suffix, re.DOTALL)
        if not m:
            raise ValueError("Mock client could not locate <source_chunk> in user_suffix.")
        doc = etree.fromstring(m.group(0).encode("utf-8"))
        ch = doc.get("chapter", "ch")
        cid = doc.get("chunk_id", "chunk")

        lines = [f'<{tag} chapter="{escape(ch)}" chunk_id="{escape(cid)}">']
        for seg in doc.xpath(".//*[local-name()='seg']"):
            sid = seg.get("id", "")
            stype = seg.get("type", "narration")
            src_txt = "".join(seg.itertext()).strip()
            placeholders = re.findall(r"\[\[IMG_\d+\]\]", src_txt)
            ph_str = (" " + " ".join(placeholders)) if placeholders else ""
            if stype == "heading":
                if re.match(r"^[０-９0-9]+$", src_txt):
                    body = src_txt.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
                else:
                    body = "Bölüm Başlığı" if self.target_lang == "tr" else "Chapter Heading"
            elif stype == "dialogue":
                body = (
                    f'"Deneme diyalog satırı {sid} için yeterli uzunlukta doğal Türkçe metin."'
                    if self.target_lang == "tr"
                    else f'"Mock dialogue line for {sid} with natural phrasing and clean rhythm."'
                )
            else:
                body = (
                    f"Deneme anlatı paragrafı {sid} için akıcı ve doğal Türkçe cümle kurulumu.{ph_str}"
                    if self.target_lang == "tr"
                    else f"Mock narration paragraph for {sid} with clean idiomatic phrasing.{ph_str}"
                )
            lines.append(f'  <seg id="{escape(sid)}">{escape(body)}</seg>')
        lines.append(f"</{tag}>")

        if is_surgical:
            reason = "mock cerrahi düzenleme geçişi" if self.target_lang == "tr" else "mock surgical pass"
            lines.append(f'<edit_log>[{{"seg_id": "mock", "reason": "{reason}"}}]</edit_log>')
        elif not is_edit:
            state_json = json.dumps(
                {
                    "active_location": f"Scene after {cid}",
                    "present_characters": ["protagonist"],
                    "last_speaker_id": "protagonist",
                    "active_tone": "steady",
                    "recent_events": [f"Completed mock Pass 1 for {cid}."],
                },
                ensure_ascii=False,
            )
            lines.append(f"<rolling_state_update>{state_json}</rolling_state_update>")
        return "\n".join(lines)

    def _call_openai(self, system_prefix: str, user_suffix: str, temperature: float) -> str:
        key = self.api_key or os.environ.get("OPENAI_API_KEY", "")
        base = (self.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prefix},
                {"role": "user", "content": user_suffix},
            ],
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        data = _http_post_json(f"{base}/chat/completions", headers, payload)
        return data["choices"][0]["message"]["content"]

    def _call_gemini(self, system_prefix: str, user_suffix: str, temperature: float) -> str:
        key = self.api_key or os.environ.get("GEMINI_API_KEY", "")
        base = (self.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{base}/models/{self.model}:generateContent?key={key}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prefix}]},
            "contents": [{"role": "user", "parts": [{"text": user_suffix}]}],
            "generationConfig": {"temperature": temperature},
        }
        data = _http_post_json(url, {"Content-Type": "application/json"}, payload)
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_anthropic(self, system_prefix: str, user_suffix: str, temperature: float) -> str:
        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        base = (self.base_url or "https://api.anthropic.com/v1").rstrip("/")
        payload = {
            "model": self.model,
            "max_tokens": 16384,
            "temperature": temperature,
            "system": [
                {
                    "type": "text",
                    "text": system_prefix,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": user_suffix}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }
        data = _http_post_json(f"{base}/messages", headers, payload)
        return "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")


def inspect_epub_spine(epub_path: Path) -> List[Dict[str, Any]]:
    """Inspect spine XHTML files of any EPUB, returning language, layout, block counts, and previews."""
    rows: List[Dict[str, Any]] = []
    with zipfile.ZipFile(epub_path, "r") as zf:
        opf_path = discover_opf_path(zf)
        opf_dir = posixpath.dirname(opf_path)
        opf_doc = parse_xhtml_bytes(zf.read(opf_path))
        detected_lang = detect_epub_language(zf)
        spine_els = opf_doc.xpath(".//*[local-name()='spine']")
        spine_dir = spine_els[0].get("page-progression-direction", "default") if spine_els else "default"
        manifest = {
            el.get("id"): el.get("href")
            for el in opf_doc.xpath(".//*[local-name()='manifest']/*[local-name()='item']")
        }
        for idx, ref in enumerate(opf_doc.xpath(".//*[local-name()='spine']/*[local-name()='itemref']"), start=1):
            href = manifest.get(ref.get("idref", ""), "")
            if not href:
                continue
            full = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
            if full not in zf.namelist():
                continue
            doc = parse_xhtml_bytes(zf.read(full))
            blocks = [
                "".join(b.itertext()).replace("\u3000", "").strip()
                for b in find_text_blocks(doc)
            ]
            non_empty = [b for b in blocks if b]
            imgs = len(doc.xpath(".//*[local-name()='img' or local-name()='image']"))
            html_cls = (doc.get("class") or "").split()
            layout = "vertical-rl" if ("vrtl" in html_cls or spine_dir == "rtl") else "horizontal-ltr"
            rows.append({
                "spine_idx": idx,
                "path": full,
                "basename": posixpath.basename(full),
                "source_lang": detected_lang,
                "layout": layout,
                "paragraphs": len(non_empty),
                "images": imgs,
                "preview": non_empty[0][:50] if non_empty else ("(illustration)" if imgs else "(empty)"),
            })
    return rows


def discover_epub_parts(epub_path: Path, chapter_filter: Optional[List[str]] = None) -> List[str]:
    """List spine XHTML parts dynamically from META-INF/container.xml -> OPF."""
    rows = inspect_epub_spine(epub_path)
    parts: List[str] = []
    for row in rows:
        full = row["path"]
        base = row["basename"]
        if "cover" in base.lower() and not chapter_filter:
            continue
        if chapter_filter:
            if not any(f == base or f == full or f in base for f in chapter_filter):
                continue
        parts.append(full)
    return parts


def _extract_rolling_state_update(raw_response: str, prev_state: dict, chunk_index: int) -> dict:
    updated = dict(prev_state)
    updated["chunk_index"] = chunk_index
    m = re.search(r"<rolling_state_update>\s*(\{.*?\})\s*</rolling_state_update>", raw_response, re.DOTALL)
    if m:
        try:
            patch = json.loads(m.group(1))
            for k in (
                "active_location",
                "present_characters",
                "last_speaker_id",
                "active_tone",
                "active_motifs_and_foreshadowing",
                "recent_events",
                "staging_new_terms",
            ):
                if k in patch:
                    updated[k] = patch[k]
        except json.JSONDecodeError:
            pass
    return updated


def _load_overlap_from_files(src_xml_path: Path, trans_xml_path: Path, n: int = 4) -> List[Tuple[str, str, str]]:
    if not src_xml_path.exists() or not trans_xml_path.exists():
        return []
    src_doc = etree.fromstring(src_xml_path.read_bytes())
    src_pairs: List[Tuple[str, str]] = []
    for el in src_doc.xpath(".//*[local-name()='seg']"):
        sid = el.get("id", "")
        inner = (el.text or "") + "".join(etree.tostring(c, encoding="unicode") for c in el)
        src_pairs.append((sid, inner.strip()))
    _, tgt_map = parse_translated_chunk_xml(trans_xml_path.read_text(encoding="utf-8"))
    return [(sid, src, tgt_map[sid]) for sid, src in src_pairs[-n:] if sid in tgt_map]


def run_book_pipeline(
    epub_path: Path,
    work_dir: Path,
    out_epub: Path,
    glossary_path: Optional[Path] = None,
    voice_matrix_path: Optional[Path] = None,
    source_lang: str = "auto",
    target_lang: str = "en",
    mode: str = "translate",
    human_draft_path: Optional[Path] = None,
    provider: str = "mock",
    pass1_model: str = "gemini-2.5-flash",
    pass2_model: str = "gemini-2.5-pro",
    chapter_id: str = "book",
    chapters: Optional[List[str]] = None,
    start_p_specs: Optional[List[str]] = None,
    max_chunk_chars: Optional[int] = None,
    book_title: Optional[str] = None,
    full_book: bool = False,
    export_md: Optional[Path] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    initial_state: Optional[dict] = None,
) -> Dict[str, Any]:
    """Execute extract -> translate (2-pass) OR surgical-edit -> QA -> lossless LTR EPUB rebuild."""
    target_lang = normalize_lang_code(target_lang)
    mode = mode.lower()
    if mode == "surgical-edit" and (not human_draft_path or not human_draft_path.exists()):
        raise ValueError("--human-draft path is required and must exist when --mode surgical-edit is used.")

    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = work_dir / "checkpoint.json"
    ckpt: Dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt_path.exists()
        else {
            "mode": mode,
            "pass1_done": [],
            "pass2_done": [],
            "surgical_done": [],
            "rolling_state": initial_state or {"chapter_id": chapter_id, "chunk_index": 0},
        }
    )

    def save_ckpt() -> None:
        tmp = ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(ckpt_path)

    manifest_path = work_dir / "manifest.json"
    if not manifest_path.exists():
        parts = discover_epub_parts(epub_path, chapter_filter=chapters)
        if not parts:
            raise ValueError(f"No matching spine parts found in {epub_path} for filter={chapters}")
        start_map: Dict[str, int] = {}
        for spec in start_p_specs or []:
            pname, pidx = spec.rsplit(":", 1)
            start_map[pname] = int(pidx)
        extract_parts(
            epub_path=epub_path,
            part_hrefs=parts,
            chapter_id=chapter_id,
            out_dir=work_dir,
            glossary_path=glossary_path,
            source_lang=source_lang,
            max_chunk_chars=max_chunk_chars,
            start_p_by_part=start_map,
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolved_source_lang = manifest.get("source_lang", normalize_lang_code(source_lang))
    all_segs = json.loads((work_dir / "segments.json").read_text(encoding="utf-8"))
    seg_lookup = {s["seg_id"]: s for s in all_segs}
    terms, forbidden_honorifics = load_qa_configs(glossary_path, voice_matrix_path)

    p1_tpl = ROOT / "prompts" / ("pass1_translator_tr.xml" if target_lang == "tr" else "pass1_translator_en.xml")
    p2_tpl = ROOT / "prompts" / ("pass2_bilingual_editor_tr.xml" if target_lang == "tr" else "pass2_bilingual_editor_en.xml")
    surgical_tpl = ROOT / "prompts" / (
        "surgical_human_editor_tr.xml" if target_lang == "tr" else "surgical_human_editor_en.xml"
    )

    p1_client = LLMClient(provider, pass1_model, api_key=api_key, base_url=base_url, target_lang=target_lang)
    p2_client = LLMClient(provider, pass2_model, api_key=api_key, base_url=base_url, target_lang=target_lang)

    (work_dir / "pass1").mkdir(exist_ok=True)
    (work_dir / "pass2").mkdir(exist_ok=True)
    (work_dir / "qa").mkdir(exist_ok=True)
    (work_dir / "states").mkdir(exist_ok=True)
    (work_dir / "edit_logs").mkdir(exist_ok=True)

    chunks = manifest["chunks"]
    prev_src_path: Optional[Path] = None
    prev_out_path: Optional[Path] = None
    human_draft_text = human_draft_path.read_text(encoding="utf-8") if human_draft_path else ""
    chunks_executed = 0

    for idx, ch_meta in enumerate(chunks, start=1):
        cid = ch_meta["chunk_id"]
        src_path = work_dir / ch_meta["xml_file"]
        p1_path = work_dir / "pass1" / f"{cid}.xml"
        p2_path = work_dir / "pass2" / f"{cid}.xml"
        state_snap_path = work_dir / "states" / f"before_{cid}.json"

        overlap = _load_overlap_from_files(prev_src_path, prev_out_path, n=4) if (prev_src_path and prev_out_path) else []

        if mode == "surgical-edit":
            if cid not in ckpt.get("surgical_done", []) or not p2_path.exists():
                state_snap_path.write_text(json.dumps(ckpt["rolling_state"], ensure_ascii=False, indent=2), encoding="utf-8")
                full_s = build_surgical_edit_prompt(
                    template_path=surgical_tpl,
                    glossary_path=glossary_path,
                    voice_matrix_path=voice_matrix_path,
                    rolling_state=ckpt["rolling_state"],
                    source_chunk_xml=src_path.read_text(encoding="utf-8"),
                    human_draft_text=human_draft_text,
                    overlap_pairs=overlap,
                    source_lang=resolved_source_lang,
                    target_lang=target_lang,
                )
                sys_prefix, usr_suffix = split_prefix_suffix(full_s)
                raw_s = p2_client.complete(sys_prefix, usr_suffix)
                m_xml = re.search(r"<edited_chunk\b[^>]*>.*</edited_chunk>", raw_s, re.DOTALL)
                p2_xml = m_xml.group(0) if m_xml else raw_s
                p2_path.write_text(p2_xml, encoding="utf-8")

                m_log = re.search(r"<edit_log>(.*?)</edit_log>", raw_s, re.DOTALL)
                if m_log:
                    (work_dir / "edit_logs" / f"{cid}_edit_log.txt").write_text(m_log.group(1).strip(), encoding="utf-8")

                ckpt["rolling_state"] = _extract_rolling_state_update(raw_s, ckpt["rolling_state"], idx)
                ckpt.setdefault("surgical_done", [])
                if cid not in ckpt["surgical_done"]:
                    ckpt["surgical_done"].append(cid)
                chunks_executed += 1
                save_ckpt()
            prev_src_path = src_path
            prev_out_path = p2_path
            continue

        if cid not in ckpt["pass1_done"] or not p1_path.exists():
            state_snap_path.write_text(json.dumps(ckpt["rolling_state"], ensure_ascii=False, indent=2), encoding="utf-8")
            full_p1 = build_pass1_prompt(
                template_path=p1_tpl,
                glossary_path=glossary_path,
                voice_matrix_path=voice_matrix_path,
                rolling_state=ckpt["rolling_state"],
                source_chunk_xml=src_path.read_text(encoding="utf-8"),
                overlap_pairs=overlap,
                source_lang=resolved_source_lang,
                target_lang=target_lang,
            )
            sys_prefix, usr_suffix = split_prefix_suffix(full_p1)
            raw_p1 = p1_client.complete(sys_prefix, usr_suffix)
            m_xml = re.search(r"<translated_chunk\b[^>]*>.*</translated_chunk>", raw_p1, re.DOTALL)
            p1_xml = m_xml.group(0) if m_xml else raw_p1
            p1_path.write_text(p1_xml, encoding="utf-8")

            ckpt["rolling_state"] = _extract_rolling_state_update(raw_p1, ckpt["rolling_state"], idx)
            if cid not in ckpt["pass1_done"]:
                ckpt["pass1_done"].append(cid)
            chunks_executed += 1
            save_ckpt()

        chunk_src_segs = {
            sid: (seg_lookup[sid]["seg_type"], seg_lookup[sid]["src_xml"]) for sid in ch_meta["seg_ids"]
        }
        chunk_placeholders = {
            sid: set(seg_lookup[sid]["inline_placeholders"])
            for sid in ch_meta["seg_ids"]
            if seg_lookup[sid].get("inline_placeholders")
        }
        p1_order, p1_map = parse_translated_chunk_xml(p1_path.read_text(encoding="utf-8"))
        qa1_flags, _ = run_chapter_qa(
            src_segs=chunk_src_segs,
            tgt_segs=p1_map,
            glossary_terms=terms,
            forbidden_honorifics=forbidden_honorifics,
            expected_inline_placeholders=chunk_placeholders,
            tgt_order=p1_order,
            target_lang=target_lang,
            source_lang=resolved_source_lang,
        )

        if cid not in ckpt["pass2_done"] or not p2_path.exists():
            entry_state = (
                json.loads(state_snap_path.read_text(encoding="utf-8"))
                if state_snap_path.exists()
                else ckpt["rolling_state"]
            )
            full_p2 = build_pass2_prompt(
                template_path=p2_tpl,
                glossary_path=glossary_path,
                voice_matrix_path=voice_matrix_path,
                rolling_state=entry_state,
                qa_flags=[asdict(f) for f in qa1_flags],
                source_chunk_xml=src_path.read_text(encoding="utf-8"),
                draft_chunk_xml=p1_path.read_text(encoding="utf-8"),
                overlap_pairs=overlap,
                source_lang=resolved_source_lang,
                target_lang=target_lang,
            )
            sys_prefix, usr_suffix = split_prefix_suffix(full_p2)
            raw_p2 = p2_client.complete(sys_prefix, usr_suffix)
            m_xml = re.search(r"<edited_chunk\b[^>]*>.*</edited_chunk>", raw_p2, re.DOTALL)
            p2_xml = m_xml.group(0) if m_xml else raw_p2
            p2_path.write_text(p2_xml, encoding="utf-8")

            if cid not in ckpt["pass2_done"]:
                ckpt["pass2_done"].append(cid)
            chunks_executed += 1
            save_ckpt()

        prev_src_path = src_path
        prev_out_path = p2_path

    full_src = {s["seg_id"]: (s["seg_type"], s["src_xml"]) for s in all_segs}
    full_ph = {s["seg_id"]: set(s["inline_placeholders"]) for s in all_segs if s.get("inline_placeholders")}
    all_tgt_order: List[str] = []
    all_tgt_segs: Dict[str, str] = {}
    for ch_meta in chunks:
        p2_path = work_dir / "pass2" / f"{ch_meta['chunk_id']}.xml"
        o, m = parse_translated_chunk_xml(p2_path.read_text(encoding="utf-8"))
        all_tgt_order.extend(o)
        all_tgt_segs.update(m)

    qa2_flags, qa2_metrics = run_chapter_qa(
        src_segs=full_src,
        tgt_segs=all_tgt_segs,
        glossary_terms=terms,
        forbidden_honorifics=forbidden_honorifics,
        expected_inline_placeholders=full_ph,
        tgt_order=all_tgt_order,
        target_lang=target_lang,
        source_lang=resolved_source_lang,
    )
    qa2_path = work_dir / "qa" / "final_qa.json"
    qa2_path.write_text(
        json.dumps({"metrics": qa2_metrics, "flags": [asdict(f) for f in qa2_flags]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    resolved_title = book_title or f"Translated Book ({chapter_id}, {target_lang.upper()} LTR)"
    rebuild_res = rebuild_epub(
        source_epub=epub_path,
        manifest_path=manifest_path,
        translated_segs=all_tgt_segs,
        out_epub=out_epub,
        book_title=resolved_title,
        pilot_only=not full_book,
        target_lang=target_lang,
    )

    md_exported: Optional[str] = None
    if export_md:
        export_markdown(all_segs, all_tgt_segs, export_md, book_title=resolved_title)
        md_exported = str(export_md)

    return {
        "work_dir": str(work_dir),
        "mode": mode,
        "source_lang": resolved_source_lang,
        "target_lang": target_lang,
        "provider": provider,
        "chunks_completed": len(chunks),
        "chunks_executed_this_run": chunks_executed,
        "qa_metrics": qa2_metrics,
        "qa_flags_count": len(qa2_flags),
        "rebuild": rebuild_res,
        "export_md": md_exported,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="epub-translate",
        description="Literary-first multi-language EPUB translator & preservation-first surgical human-draft editor.",
    )
    ap.add_argument("--epub", type=Path, default=None, help="Input EPUB path (any language, horizontal or vertical-RL)")
    ap.add_argument("--list-parts", action="store_true", help="Inspect EPUB spine parts, language, and layout, then exit")
    ap.add_argument(
        "--init-config",
        type=Path,
        default=None,
        metavar="DIR",
        help="Copy starter glossary.json and voice_matrix.yaml templates into DIR and exit",
    )
    ap.add_argument("--force", action="store_true", help="Overwrite existing templates when used with --init-config")
    ap.add_argument("--work-dir", type=Path, default=None, help="Working directory for chunks, checkpoints, and QA logs")
    ap.add_argument("--out-epub", type=Path, default=None, help="Output horizontal-LTR EPUB path")
    ap.add_argument("--export-md", type=Path, default=None, help="Optional Markdown prose export path")
    ap.add_argument("--glossary", type=Path, default=None, help="Optional glossary JSON (omit for zero-config)")
    ap.add_argument("--voice-matrix", type=Path, default=None, help="Optional voice matrix YAML (omit for zero-config)")
    ap.add_argument("--mode", choices=["translate", "surgical-edit"], default="translate")
    ap.add_argument(
        "--human-draft",
        type=Path,
        default=None,
        help="Existing human translation text (required for --mode surgical-edit)",
    )
    ap.add_argument(
        "--source-lang",
        default="auto",
        help="Source language code (default: auto from EPUB metadata/script; e.g. ja, en, zh, ko, de, fr, ru)",
    )
    ap.add_argument(
        "--target-lang",
        default="en",
        help="Target language code (dedicated literary prompts/QA for en & tr; any ISO code supported, e.g. de, fr, es)",
    )
    ap.add_argument("--provider", choices=["mock", "openai", "gemini", "anthropic"], default="mock")
    ap.add_argument("--pass1-model", default="gemini-2.5-flash")
    ap.add_argument("--pass2-model", default="gemini-2.5-pro")
    ap.add_argument("--chapter-id", default="book")
    ap.add_argument("--chapters", nargs="*", default=None, help="Part filename filters (e.g. ch01.xhtml)")
    ap.add_argument("--start-p", nargs="*", default=[], help="Optional part:block_index trim")
    ap.add_argument("--max-chunk-chars", type=int, default=None, help="Auto-calibrated (~5500 CJK / ~12000 Latin)")
    ap.add_argument("--title", default=None, help="Book title written into output EPUB metadata & TOC")
    ap.add_argument("--full-book", action="store_true", help="Keep all spine items in rebuilt EPUB")
    ap.add_argument("--base-url", default=None, help="Optional custom OpenAI-compatible/Gemini/Anthropic base URL")
    args = ap.parse_args()

    if args.init_config:
        res = init_config_dir(args.init_config, force=args.force)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if not args.epub:
        ap.error("--epub is required unless --init-config is set.")

    if args.list_parts:
        rows = inspect_epub_spine(args.epub)
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return

    if not args.work_dir or not args.out_epub:
        ap.error("--work-dir and --out-epub are required unless --list-parts or --init-config is set.")

    res = run_book_pipeline(
        epub_path=args.epub,
        work_dir=args.work_dir,
        out_epub=args.out_epub,
        glossary_path=args.glossary,
        voice_matrix_path=args.voice_matrix,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        mode=args.mode,
        human_draft_path=args.human_draft,
        provider=args.provider,
        pass1_model=args.pass1_model,
        pass2_model=args.pass2_model,
        chapter_id=args.chapter_id,
        chapters=args.chapters,
        start_p_specs=args.start_p,
        max_chunk_chars=args.max_chunk_chars,
        book_title=args.title,
        full_book=args.full_book,
        export_md=args.export_md,
        base_url=args.base_url,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
