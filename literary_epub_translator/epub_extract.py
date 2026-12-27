"""Lossless Multi-Language EPUB Extractor -> XML <seg id> chunks + DOM skeleton.

Supports any EPUB (EPUB2/EPUB3, horizontal LTR or vertical-RL `vrtl`) across
any source language (`auto`, `ja`, `en`, `zh`, `ko`, `de`, `fr`, `es`, `ru`, ...).
Preserves all <img>, SVG <image>, <hr>, and blank-line scene breaks inside the
XHTML DOM skeleton while extracting translatable <p> and <h1>/<h2>/<h3> blocks into
strict 1:1 XML <seg id="..."> segments with:
  - Automatic source-language detection from OPF `<dc:language>` (fallback: script detection)
  - Built-in Japanese `<ruby>` classification (strips ordinary furigana, preserves authorial
    ateji/gikun as `<ateji base="..." reading="..."/>`) and sesame emphasis dots (`<em-dot>`)
  - Universal dialogue & chapter heading classification (CJK & Latin/Cyrillic punctuation)
  - Inline <img> placeholder locking (`[[IMG_01]]`, etc.)
  - Natural scene/section-aligned chunking (auto-calibrated for CJK vs space-delimited scripts)
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from xml.sax.saxutils import escape

from lxml import etree

XHTML_NS = "http://www.w3.org/1999/xhtml"
BLOCK_TAGS = ("p", "h1", "h2", "h3")
HEADING_TAGS = {"h1", "h2", "h3"}
CJK_LANGS = {"ja", "zh", "ko"}

RE_KATAKANA_OR_LATIN = re.compile(r"[\u30A0-\u30FF\u30FC・A-Za-zＡ-Ｚａ-ｚ]")
RE_PURE_SECTION_NUM = re.compile(r"^(?:[０-９0-9一二三四五六七八九十]+|[IVXLCDM]+\.?)$")
RE_CHAPTER_TITLE = re.compile(
    r"^(?:"
    r"第[一二三四五六七八九十百千0-9０-９]+[章話部節編回幕]|"
    r"プロローグ|エピローグ|あとがき|はじめに|おわりに|序章|終章|目次|"
    r"제\s*[0-9]+\s*[장화부편]|프롤로그|에필로그|"
    r"(?:chapter|prologue|epilogue|part|book|act|section|interlude|afterword|preface|foreword)\b|"
    r"(?:bölüm|kısım|önsöz|sonsöz|giriş)\b|"
    r"(?:kapitel|chapitre|capítulo|глава)\b"
    r")",
    re.IGNORECASE,
)
RE_SESAME_CLASS = re.compile(r"(em-sesame|sesame|bouten|emphasis-dot)", re.IGNORECASE)
DIALOGUE_OPENERS = ("「", "『", '"', "\u201c", "«", "— ", "– ")


@dataclass
class Segment:
    seg_id: str
    part_href: str
    p_index: int
    seg_type: str  # narration | dialogue | heading
    src_xml: str   # inner XML with <ateji/>, <em-dot>, [[IMG_xx]]
    src_plain: str # plain source text for length/glossary/visceral checks
    char_count: int
    inline_placeholders: List[str]
    has_ateji: bool
    is_scene_break_before: bool = False
    source_tag: str = "p"


def _local(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def parse_xhtml_bytes(raw_bytes: bytes) -> etree._Element:
    """Parse XHTML bytes safely, stripping any leading UTF-8 BOM."""
    return etree.fromstring(raw_bytes.lstrip(b"\xef\xbb\xbf"))


def normalize_lang_code(raw: Optional[str]) -> str:
    """Normalize BCP-47 / ISO language tags (e.g. 'ja-JP' -> 'ja', 'en-US' -> 'en')."""
    if not raw:
        return "auto"
    cleaned = raw.strip().lower().replace("_", "-")
    primary = cleaned.split("-", 1)[0]
    aliases = {
        "jp": "ja",
        "jpn": "ja",
        "japanese": "ja",
        "eng": "en",
        "english": "en",
        "tur": "tr",
        "turkish": "tr",
        "zho": "zh",
        "chi": "zh",
        "chinese": "zh",
        "kor": "ko",
        "korean": "ko",
        "rus": "ru",
        "deu": "de",
        "ger": "de",
        "fra": "fr",
        "fre": "fr",
        "spa": "es",
    }
    return aliases.get(primary, primary)


def detect_script_language(sample_text: str) -> str:
    """Fallback script-based language guess when OPF metadata is missing."""
    if re.search(r"[\u3040-\u309F\u30A0-\u30FF]", sample_text):
        return "ja"
    if re.search(r"[\uAC00-\uD7AF]", sample_text):
        return "ko"
    if re.search(r"[\u4E00-\u9FFF]", sample_text):
        return "zh"
    if re.search(r"[\u0400-\u04FF]", sample_text):
        return "ru"
    if re.search(r"[\u0600-\u06FF]", sample_text):
        return "ar"
    return "en"


def detect_epub_language(zf: zipfile.ZipFile, fallback_sample: str = "") -> str:
    """Read OPF `<dc:language>` if present, else infer from sample text."""
    opf_path: Optional[str] = None
    if "META-INF/container.xml" in zf.namelist():
        doc = parse_xhtml_bytes(zf.read("META-INF/container.xml"))
        rootfiles = doc.xpath(".//*[local-name()='rootfile']/@full-path")
        if rootfiles:
            opf_path = rootfiles[0]
    if not opf_path:
        for name in zf.namelist():
            if name.endswith(".opf"):
                opf_path = name
                break
    if opf_path and opf_path in zf.namelist():
        opf_doc = parse_xhtml_bytes(zf.read(opf_path))
        langs = opf_doc.xpath(".//*[local-name()='language']/text()")
        if langs:
            norm = normalize_lang_code(langs[0])
            if norm and norm not in {"auto", "und"}:
                return norm
    return detect_script_language(fallback_sample)


def find_text_blocks(doc: etree._Element) -> List[etree._Element]:
    """Return top-level translatable <p>, <h1>, <h2>, <h3> elements in document order."""
    candidates = doc.xpath(
        ".//*[local-name()='p' or local-name()='h1' or local-name()='h2' or local-name()='h3']"
    )
    block_set = set(BLOCK_TAGS)
    result: List[etree._Element] = []
    for el in candidates:
        if any(_local(anc.tag) in block_set for anc in el.iterancestors()):
            continue
        result.append(el)
    return result


def resolve_part_in_zip(zf: zipfile.ZipFile, href: str) -> str:
    """Resolve either a full zip path or a bare filename against the EPUB archive."""
    names = set(zf.namelist())
    if href in names:
        return href
    if f"OEBPS/Text/{href}" in names:
        return f"OEBPS/Text/{href}"
    matches = [n for n in zf.namelist() if posixpath.basename(n) == posixpath.basename(href)]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"Could not resolve EPUB part '{href}' (matches={matches})")


def load_ateji_overrides(glossary_path: Optional[Path]) -> Set[Tuple[str, str]]:
    """Load explicit (src_canonical/jp_canonical, trigger_reading) pairs from glossary.json."""
    overrides: Set[Tuple[str, str]] = set()
    if not glossary_path or not glossary_path.exists():
        return overrides
    data = json.loads(glossary_path.read_text(encoding="utf-8"))
    for term in data.get("terms", []):
        rule = term.get("ateji_rule")
        key = term.get("src_canonical") or term.get("jp_canonical")
        if rule and rule.get("trigger_reading") and key:
            overrides.add((key, rule["trigger_reading"]))
    return overrides


def is_ateji_ruby(base: str, reading: str, overrides: Set[Tuple[str, str]]) -> bool:
    """Distinguish authorial ateji/gikun from ordinary phonetic furigana."""
    base_s = base.strip()
    rt_s = reading.strip()
    if not base_s or not rt_s:
        return False
    if (base_s, rt_s) in overrides:
        return True
    if RE_KATAKANA_OR_LATIN.search(rt_s):
        return True
    if RE_KATAKANA_OR_LATIN.search(base_s) and base_s != rt_s:
        return True
    return False


def serialize_ruby(ruby_el: etree._Element, overrides: Set[Tuple[str, str]]) -> Tuple[str, str, bool]:
    """Return (xml_fragment, plain_text, has_ateji) for a <ruby> element."""
    base_parts: List[str] = []
    rt_parts: List[str] = []
    if ruby_el.text:
        base_parts.append(ruby_el.text)
    for child in ruby_el:
        lname = _local(child.tag)
        if lname == "rt":
            rt_parts.append("".join(child.itertext()))
        elif lname == "rp":
            pass
        else:
            base_parts.append("".join(child.itertext()))
        if child.tail:
            base_parts.append(child.tail)

    base = "".join(base_parts)
    reading = "".join(rt_parts)
    if is_ateji_ruby(base, reading, overrides):
        xml_frag = f'<ateji base="{escape(base)}" reading="{escape(reading)}"/>'
        return xml_frag, f"{base}({reading})", True
    return escape(base), base, False


def serialize_paragraph(
    p_el: etree._Element,
    overrides: Set[Tuple[str, str]],
) -> Tuple[str, str, List[Dict[str, str]], bool]:
    """Convert an XHTML block element (<p>/<h1>/<h2>/<h3>) into segment inner XML + plain text."""
    xml_parts: List[str] = []
    plain_parts: List[str] = []
    img_records: List[Dict[str, str]] = []
    has_ateji = False

    def walk(node: etree._Element, is_root: bool = False) -> None:
        nonlocal has_ateji
        if is_root and node.text:
            xml_parts.append(escape(node.text))
            plain_parts.append(node.text)
        for child in node:
            lname = _local(child.tag)
            if lname == "ruby":
                r_xml, r_plain, r_ateji = serialize_ruby(child, overrides)
                xml_parts.append(r_xml)
                plain_parts.append(r_plain)
                has_ateji = has_ateji or r_ateji
            elif lname == "img":
                idx = len(img_records) + 1
                token = f"[[IMG_{idx:02d}]]"
                img_records.append({
                    "token": token,
                    "html": etree.tostring(child, encoding="unicode"),
                })
                xml_parts.append(token)
                plain_parts.append(token)
            elif lname == "br":
                xml_parts.append(" ")
                plain_parts.append(" ")
            elif lname == "span":
                cls = child.get("class", "")
                if RE_SESAME_CLASS.search(cls):
                    inner_txt = "".join(child.itertext())
                    xml_parts.append(f"<em-dot>{escape(inner_txt)}</em-dot>")
                    plain_parts.append(inner_txt)
                else:
                    if child.text:
                        xml_parts.append(escape(child.text))
                        plain_parts.append(child.text)
                    walk(child, is_root=False)
            else:
                if child.text:
                    xml_parts.append(escape(child.text))
                    plain_parts.append(child.text)
                walk(child, is_root=False)

            if child.tail:
                xml_parts.append(escape(child.tail))
                plain_parts.append(child.tail)

    walk(p_el, is_root=True)
    xml_str = "".join(xml_parts).strip()
    plain_str = "".join(plain_parts).strip()
    return xml_str, plain_str, img_records, has_ateji


def classify_segment_type(block_el: etree._Element, plain_text: str) -> str:
    """Classify a block element as heading, dialogue, or narration (language-agnostic)."""
    if _local(block_el.tag) in HEADING_TAGS:
        return "heading"
    stripped = plain_text.lstrip("\u3000 \t")
    cls = block_el.get("class", "")
    child_classes = " ".join(el.get("class", "") for el in block_el.iter())
    if RE_PURE_SECTION_NUM.match(stripped) or (len(stripped) <= 90 and RE_CHAPTER_TITLE.match(stripped)):
        return "heading"
    if "font-1em20" in cls or "font-1em20" in child_classes:
        return "heading"
    if stripped.startswith("『") and stripped.endswith("』"):
        return "dialogue"
    if any(stripped.startswith(op) for op in DIALOGUE_OPENERS):
        return "dialogue"
    return "narration"


def extract_parts(
    epub_path: Path,
    part_hrefs: List[str],
    chapter_id: str,
    out_dir: Path,
    glossary_path: Optional[Path] = None,
    source_lang: str = "auto",
    max_chunk_chars: Optional[int] = None,
    start_p_by_part: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Extract specified XHTML parts from any EPUB into segments, chunks, and DOM skeleton."""
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = load_ateji_overrides(glossary_path)
    req_lang = normalize_lang_code(source_lang)

    segments: List[Segment] = []
    skeleton_parts: Dict[str, Any] = {}
    resolved_hrefs: List[str] = []
    seg_counter = 0

    with zipfile.ZipFile(epub_path, "r") as zf:
        for href in part_hrefs:
            full_path = resolve_part_in_zip(zf, href)
            resolved_hrefs.append(full_path)
            raw_bytes = zf.read(full_path)
            doc = parse_xhtml_bytes(raw_bytes)
            blocks = find_text_blocks(doc)

            part_imgs = [el.get("src") for el in doc.xpath(".//*[local-name()='img']")]
            part_svgs = [
                el.get("{http://www.w3.org/1999/xlink}href") or el.get("href")
                for el in doc.xpath(".//*[local-name()='image']")
            ]
            p_map: Dict[str, Any] = {}
            blank_seen = False
            start_p = 0
            if start_p_by_part:
                start_p = start_p_by_part.get(
                    full_path,
                    start_p_by_part.get(href, start_p_by_part.get(posixpath.basename(full_path), 0)),
                )

            for p_idx, block_el in enumerate(blocks):
                if p_idx < start_p:
                    continue
                tag_name = _local(block_el.tag)
                xml_inner, plain_text, img_records, has_ateji = serialize_paragraph(block_el, overrides)
                meaningful = plain_text.replace("\u3000", "").strip()
                if not meaningful and not img_records:
                    blank_seen = True
                    continue

                seg_counter += 1
                seg_id = f"{chapter_id}_{seg_counter:04d}"
                seg_type = classify_segment_type(block_el, plain_text)
                xml_clean = xml_inner.lstrip("\u3000")
                plain_clean = plain_text.lstrip("\u3000")
                char_count = len(re.sub(r"\s+", "", plain_clean))

                seg = Segment(
                    seg_id=seg_id,
                    part_href=full_path,
                    p_index=p_idx,
                    seg_type=seg_type,
                    src_xml=xml_clean,
                    src_plain=plain_clean,
                    char_count=char_count,
                    inline_placeholders=[r["token"] for r in img_records],
                    has_ateji=has_ateji,
                    is_scene_break_before=blank_seen,
                    source_tag=tag_name,
                )
                segments.append(seg)
                p_map[str(p_idx)] = {
                    "seg_id": seg_id,
                    "seg_type": seg_type,
                    "tag": tag_name,
                    "inline_imgs": img_records,
                }
                blank_seen = False

            skeleton_parts[full_path] = {
                "is_illustration_only": len(p_map) == 0 and (len(part_imgs) > 0 or len(part_svgs) > 0),
                "total_p": len(blocks),
                "trim_before_p": start_p,
                "img_srcs": part_imgs,
                "svg_hrefs": part_svgs,
                "p_to_seg": p_map,
            }

        sample_text = " ".join(s.src_plain for s in segments[:20])
        resolved_source_lang = detect_epub_language(zf, sample_text) if req_lang == "auto" else req_lang

    resolved_max_chars = (
        max_chunk_chars
        if max_chunk_chars is not None
        else (5500 if resolved_source_lang in CJK_LANGS else 12000)
    )
    chunks = build_scene_aligned_chunks(segments, chapter_id=chapter_id, max_chunk_chars=resolved_max_chars)

    manifest = {
        "chapter_id": chapter_id,
        "source_epub": str(epub_path),
        "source_lang": resolved_source_lang,
        "part_hrefs": resolved_hrefs,
        "max_chunk_chars": resolved_max_chars,
        "total_segments": len(segments),
        "total_source_chars": sum(s.char_count for s in segments),
        "ateji_segments": [s.seg_id for s in segments if s.has_ateji],
        "parts": skeleton_parts,
        "chunks": [
            {
                "chunk_id": c["chunk_id"],
                "part_hrefs": sorted(list({s.part_href for s in c["segments"]})),
                "seg_ids": [s.seg_id for s in c["segments"]],
                "seg_count": len(c["segments"]),
                "source_chars": sum(s.char_count for s in c["segments"]),
                "xml_file": f"chunks/{c['chunk_id']}.xml",
            }
            for c in chunks
        ],
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "segments.json").write_text(
        json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for c in chunks:
        xml_text = render_source_chunk_xml(chapter_id, c["chunk_id"], c["segments"], source_lang=resolved_source_lang)
        (chunks_dir / f"{c['chunk_id']}.xml").write_text(xml_text, encoding="utf-8")

    return manifest


def build_scene_aligned_chunks(
    segments: List[Segment],
    chapter_id: str,
    max_chunk_chars: int = 5500,
) -> List[Dict[str, Any]]:
    """Group segments into natural scene/section chunks without mid-scene cuts."""
    by_part: List[List[Segment]] = []
    for seg in segments:
        if not by_part or by_part[-1][0].part_href != seg.part_href:
            by_part.append([seg])
        else:
            by_part[-1].append(seg)

    raw_chunks: List[List[Segment]] = []
    for part_segs in by_part:
        part_chars = sum(s.char_count for s in part_segs)
        if part_chars <= max_chunk_chars:
            raw_chunks.append(part_segs)
            continue

        section_groups: List[List[Segment]] = []
        current: List[Segment] = []
        for seg in part_segs:
            is_sec_num = seg.seg_type == "heading" and RE_PURE_SECTION_NUM.match(seg.src_plain.strip())
            if is_sec_num and current:
                section_groups.append(current)
                current = [seg]
            else:
                current.append(seg)
        if current:
            section_groups.append(current)

        buf: List[Segment] = []
        buf_chars = 0
        for grp in section_groups:
            grp_chars = sum(s.char_count for s in grp)
            if buf and buf_chars + grp_chars > max_chunk_chars:
                raw_chunks.append(buf)
                buf = []
                buf_chars = 0
            if grp_chars <= int(max_chunk_chars * 1.25):
                buf.extend(grp)
                buf_chars += grp_chars
            else:
                for seg in grp:
                    if buf and (
                        (seg.is_scene_break_before and buf_chars >= int(max_chunk_chars * 0.7))
                        or buf_chars + seg.char_count > max_chunk_chars
                    ):
                        raw_chunks.append(buf)
                        buf = []
                        buf_chars = 0
                    buf.append(seg)
                    buf_chars += seg.char_count
        if buf:
            raw_chunks.append(buf)

    result: List[Dict[str, Any]] = []
    for idx, seg_list in enumerate(raw_chunks, start=1):
        result.append({
            "chunk_id": f"{chapter_id}_chunk{idx:02d}",
            "segments": seg_list,
        })
    return result


def render_source_chunk_xml(
    chapter_id: str,
    chunk_id: str,
    segments: List[Segment],
    source_lang: str = "auto",
) -> str:
    lines = [
        f'<source_chunk chapter="{escape(chapter_id)}" chunk_id="{escape(chunk_id)}" source_lang="{escape(source_lang)}">'
    ]
    for seg in segments:
        lines.append(f'  <seg id="{escape(seg.seg_id)}" type="{escape(seg.seg_type)}">{seg.src_xml}</seg>')
    lines.append("</source_chunk>")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract EPUB parts into 1:1 <seg id> XML chunks.")
    ap.add_argument("--epub", required=True, type=Path)
    ap.add_argument("--parts", required=True, nargs="+", help="Part filenames or zip paths")
    ap.add_argument("--chapter-id", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--source-lang", default="auto")
    ap.add_argument("--glossary", type=Path, default=None)
    ap.add_argument("--max-chunk-chars", type=int, default=None)
    ap.add_argument("--start-p", nargs="*", default=[], help="Optional part:block_index trims")
    args = ap.parse_args()

    start_map: Dict[str, int] = {}
    for spec in args.start_p:
        pname, pidx = spec.rsplit(":", 1)
        start_map[pname] = int(pidx)

    manifest = extract_parts(
        epub_path=args.epub,
        part_hrefs=args.parts,
        chapter_id=args.chapter_id,
        out_dir=args.out_dir,
        glossary_path=args.glossary,
        source_lang=args.source_lang,
        max_chunk_chars=args.max_chunk_chars,
        start_p_by_part=start_map,
    )
    print(json.dumps({
        "chapter_id": manifest["chapter_id"],
        "source_lang": manifest["source_lang"],
        "total_segments": manifest["total_segments"],
        "total_source_chars": manifest["total_source_chars"],
        "ateji_segments": manifest["ateji_segments"],
        "chunks": [(c["chunk_id"], c["seg_count"], c["source_chars"]) for c in manifest["chunks"]],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
