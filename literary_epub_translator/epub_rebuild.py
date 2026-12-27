"""Lossless LTR EPUB Rebuilder & Markdown Exporter for Multi-Language EPUBs.

Handles both vertical-RL (`vrtl`, e.g., Japanese/Chinese vertical books) and standard
horizontal EPUBs (English, European, Korean, modern novels, non-fiction).
Features:
  - Dynamic OPF discovery via META-INF/container.xml
  - 1:1 <seg id="..."> XHTML injection for <p> and <h1>/<h2>/<h3> blocks + inline <img> restoration
  - Automatic vertical-RL -> horizontal-LTR conversion (`dir="ltr"`, clean LTR CSS)
  - Automatic `toc.ncx` and EPUB3 `nav.xhtml` heading translation (and pruning in pilot_only mode)
  - Strict `verify_rebuilt_xhtml_assets()` check on every rebuilt XHTML file
  - Optional clean Markdown export (`export_markdown`) for easy reading and diffing
"""
from __future__ import annotations

import argparse
import html
import json
import posixpath
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from lxml import etree

from literary_epub_translator.epub_extract import HEADING_TAGS, _local, find_text_blocks, parse_xhtml_bytes
from literary_epub_translator.qa_linter import QAFlag, parse_translated_chunk_xml, verify_rebuilt_xhtml_assets

XHTML_NS = "http://www.w3.org/1999/xhtml"
OPF_NS = "http://www.idpf.org/2007/opf"

LTR_READER_CSS = """@charset "UTF-8";
html, body {
  writing-mode: horizontal-tb !important;
  -webkit-writing-mode: horizontal-tb !important;
  -epub-writing-mode: horizontal-tb !important;
  direction: ltr !important;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1em;
  line-height: 1.65;
  color: #1c1c1c;
  margin: 0;
  padding: 0;
}
body {
  margin: 1.2em 1.4em;
}
div.main {
  max-width: 42em;
  margin: 0 auto;
}
h1, h2, h3 {
  text-indent: 0;
  text-align: center;
  font-weight: 700;
  letter-spacing: 0.02em;
  margin: 1.8em 0 1.1em 0;
}
h1 { font-size: 1.45em; }
h2 { font-size: 1.25em; }
h3 { font-size: 1.12em; }
p {
  margin: 0 0 0.55em 0;
  text-indent: 1.25em;
  text-align: left;
  orphans: 2;
  widows: 2;
}
p.ltr-heading {
  text-indent: 0;
  text-align: center;
  font-weight: 700;
  font-size: 1.35em;
  margin: 1.8em 0 1.2em 0;
  letter-spacing: 0.02em;
}
p.ltr-section {
  text-indent: 0;
  text-align: center;
  font-weight: 700;
  font-size: 1.15em;
  margin: 1.6em 0 1.0em 0;
}
p.ltr-spacer {
  text-indent: 0;
  height: 0.9em;
  margin: 0.4em 0;
}
em, i {
  font-style: italic;
}
strong, b {
  font-weight: 700;
}
"""

STATIC_TOC_LABELS = {
    "en": {
        "目次": "Table of Contents",
        "目录": "Table of Contents",
        "목차": "Table of Contents",
        "İçindekiler": "Table of Contents",
        "本編": "Main Text",
        "奥付": "Colophon",
        "あとがき": "Afterword",
        "はじめに": "Preface",
        "おわりに": "Afterword",
        "Table of contents": "Table of Contents",
    },
    "tr": {
        "目次": "İçindekiler",
        "目录": "İçindekiler",
        "목차": "İçindekiler",
        "CONTENTS": "İçindekiler",
        "Contents": "İçindekiler",
        "Table of Contents": "İçindekiler",
        "Table of contents": "İçindekiler",
        "Guide": "Rehber",
        "Cover": "Kapak",
        "本編": "Ana Metin",
        "奥付": "Künye",
        "あとがき": "Sonsöz",
        "Afterword": "Sonsöz",
        "Preface": "Önsöz",
        "はじめに": "Önsöz",
        "おわりに": "Sonsöz",
    },
}


def discover_opf_path(zf: zipfile.ZipFile) -> str:
    """Resolve the OPF package path dynamically from META-INF/container.xml."""
    if "META-INF/container.xml" in zf.namelist():
        doc = parse_xhtml_bytes(zf.read("META-INF/container.xml"))
        rootfiles = doc.xpath(".//*[local-name()='rootfile']/@full-path")
        if rootfiles:
            return rootfiles[0]
    for name in zf.namelist():
        if name.endswith(".opf"):
            return name
    raise FileNotFoundError("Could not locate OPF package file in EPUB.")


def _resolve_zip_path(base_dir: str, rel_href: str) -> str:
    clean_href = rel_href.split("#", 1)[0]
    if not base_dir:
        return posixpath.normpath(clean_href)
    return posixpath.normpath(posixpath.join(base_dir, clean_href))


def _relative_href(from_file: str, to_file: str) -> str:
    from_dir = posixpath.dirname(from_file)
    return posixpath.relpath(to_file, start=from_dir or ".")


def _replace_vrtl_class(el: etree._Element) -> None:
    cls = el.get("class")
    if not cls:
        return
    tokens = cls.split()
    if "vrtl" in tokens:
        el.set("class", " ".join("hltr" if t == "vrtl" else t for t in tokens))


def _inject_inner_xhtml(block_el: etree._Element, inner_text: str, inline_imgs: List[Dict[str, str]]) -> None:
    restored = inner_text
    for rec in inline_imgs:
        restored = restored.replace(rec["token"], rec["html"])

    restored = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)", "&amp;", restored)
    wrapper = f'<div xmlns="{XHTML_NS}">{restored}</div>'
    parsed = etree.fromstring(wrapper.encode("utf-8"))

    block_el.text = parsed.text
    for child in list(block_el):
        block_el.remove(child)
    for child in parsed:
        block_el.append(child)


def rebuild_xhtml_part(
    src_bytes: bytes,
    part_skeleton: Dict[str, Any],
    translated_segs: Dict[str, str],
    book_title: str,
    target_lang: str,
    css_rel_href: str,
) -> bytes:
    """Rebuild a single XHTML document into clean horizontal-LTR target language."""
    doc = parse_xhtml_bytes(src_bytes)

    doc.set("{http://www.w3.org/XML/1998/namespace}lang", target_lang)
    doc.set("lang", target_lang)
    doc.set("dir", "ltr")
    _replace_vrtl_class(doc)
    for body_el in doc.xpath(".//*[local-name()='body']"):
        _replace_vrtl_class(body_el)

    for t_el in doc.xpath(".//*[local-name()='title']"):
        t_el.text = book_title

    if part_skeleton.get("is_illustration_only"):
        return etree.tostring(doc, xml_declaration=True, encoding="UTF-8", doctype="<!DOCTYPE html>")

    links = doc.xpath(".//*[local-name()='link' and @rel='stylesheet']")
    if links:
        for link_el in links:
            link_el.set("href", css_rel_href)
    else:
        heads = doc.xpath(".//*[local-name()='head']")
        if heads:
            etree.SubElement(
                heads[0],
                f"{{{XHTML_NS}}}link",
                rel="stylesheet",
                type="text/css",
                href=css_rel_href,
            )

    blocks = find_text_blocks(doc)
    p_to_seg = part_skeleton.get("p_to_seg", {})
    trim_before_p = int(part_skeleton.get("trim_before_p", 0))

    for p_idx, block_el in enumerate(blocks):
        if p_idx < trim_before_p:
            parent = block_el.getparent()
            if parent is not None:
                parent.remove(block_el)
            continue
        key = str(p_idx)
        tag_name = _local(block_el.tag)
        if key not in p_to_seg:
            if tag_name == "p":
                block_el.set("class", "ltr-spacer")
            continue

        info = p_to_seg[key]
        seg_id = info["seg_id"]
        seg_type = info["seg_type"]
        if seg_id not in translated_segs:
            raise KeyError(f"Missing translation for segment {seg_id}")

        tgt_text = translated_segs[seg_id]
        _inject_inner_xhtml(block_el, tgt_text, info.get("inline_imgs", []))

        if tag_name in HEADING_TAGS:
            _replace_vrtl_class(block_el)
        elif seg_type == "heading":
            stripped = re.sub(r"<[^>]+>", "", tgt_text).strip()
            if re.match(r"^[0-9]+$", stripped):
                block_el.set("class", "ltr-section")
            else:
                block_el.set("class", "ltr-heading")
        else:
            if "class" in block_el.attrib:
                del block_el.attrib["class"]

    return etree.tostring(doc, xml_declaration=True, encoding="UTF-8", doctype="<!DOCTYPE html>")


def _collect_part_headings(
    parts_meta: Dict[str, Any],
    translated_segs: Dict[str, str],
) -> Dict[str, str]:
    headings: Dict[str, str] = {}
    for full_path, skel in parts_meta.items():
        p_to_seg = skel.get("p_to_seg", {})
        for p_idx in sorted(p_to_seg.keys(), key=int):
            info = p_to_seg[p_idx]
            if info.get("seg_type") == "heading":
                raw = translated_segs.get(info["seg_id"], "")
                plain = re.sub(r"<[^>]+>", "", raw).strip()
                if plain and not re.match(r"^[0-9]+$", plain):
                    headings[full_path] = plain
                    break
    return headings


def _rewrite_toc_ncx(
    ncx_bytes: bytes,
    ncx_zip_path: str,
    part_headings: Dict[str, str],
    keep_zip_paths: Optional[set],
    book_title: str,
    target_lang: str,
) -> bytes:
    doc = parse_xhtml_bytes(ncx_bytes)
    doc.set("{http://www.w3.org/XML/1998/namespace}lang", target_lang)
    ncx_dir = posixpath.dirname(ncx_zip_path)
    static_map = STATIC_TOC_LABELS.get(target_lang, {})

    for title_txt in doc.xpath(".//*[local-name()='docTitle']/*[local-name()='text']"):
        title_txt.text = book_title

    nav_map = doc.xpath(".//*[local-name()='navMap']")
    if nav_map:
        order = 1
        for np in list(nav_map[0].xpath("./*[local-name()='navPoint']")):
            content_els = np.xpath("./*[local-name()='content']")
            label_els = np.xpath("./*[local-name()='navLabel']/*[local-name()='text']")
            src_href = content_els[0].get("src", "") if content_els else ""
            target_zip = _resolve_zip_path(ncx_dir, src_href) if src_href else ""

            if keep_zip_paths is not None and target_zip not in keep_zip_paths:
                nav_map[0].remove(np)
                continue

            if label_els:
                cur_label = (label_els[0].text or "").strip()
                if target_zip in part_headings:
                    label_els[0].text = part_headings[target_zip]
                elif cur_label in static_map:
                    label_els[0].text = static_map[cur_label]

            np.set("playOrder", str(order))
            order += 1

    return etree.tostring(doc, xml_declaration=True, encoding="UTF-8")


def _rewrite_nav_xhtml(
    nav_bytes: bytes,
    nav_zip_path: str,
    part_headings: Dict[str, str],
    keep_zip_paths: Optional[set],
    book_title: str,
    target_lang: str,
) -> bytes:
    doc = parse_xhtml_bytes(nav_bytes)
    doc.set("{http://www.w3.org/XML/1998/namespace}lang", target_lang)
    doc.set("lang", target_lang)
    doc.set("dir", "ltr")
    nav_dir = posixpath.dirname(nav_zip_path)
    static_map = STATIC_TOC_LABELS.get(target_lang, {})

    for t_el in doc.xpath(".//*[local-name()='title']"):
        t_el.text = book_title
    for h_el in doc.xpath(".//*[local-name()='h1' or local-name()='h2']"):
        txt = (h_el.text or "").strip()
        if txt in static_map:
            h_el.text = static_map[txt]

    for nav_el in doc.xpath(".//*[local-name()='nav']"):
        is_toc = (nav_el.get("id") == "toc") or any("toc" in str(v) for v in nav_el.attrib.values())
        for li in list(nav_el.xpath(".//*[local-name()='li']")):
            a_els = li.xpath("./*[local-name()='a']")
            if not a_els:
                continue
            href = a_els[0].get("href", "")
            target_zip = _resolve_zip_path(nav_dir, href) if href else ""
            cur_text = (a_els[0].text or "").strip()

            if is_toc and keep_zip_paths is not None and target_zip not in keep_zip_paths:
                parent = li.getparent()
                if parent is not None:
                    parent.remove(li)
                continue

            if target_zip in part_headings:
                a_els[0].text = part_headings[target_zip]
            elif cur_text in static_map:
                a_els[0].text = static_map[cur_text]

    return etree.tostring(doc, xml_declaration=True, encoding="UTF-8", doctype="<!DOCTYPE html>")


def _inline_xhtml_to_markdown(text: str) -> str:
    out = re.sub(r"<(em|i)\b[^>]*>(.*?)</\1>", r"*\2*", text, flags=re.DOTALL | re.IGNORECASE)
    out = re.sub(r"<(strong|b)\b[^>]*>(.*?)</\1>", r"**\2**", out, flags=re.DOTALL | re.IGNORECASE)
    out = re.sub(r"<[^>]+>", "", out)
    return html.unescape(out).strip()


def export_markdown(
    segments: List[Dict[str, Any]],
    translated_segs: Dict[str, str],
    out_md: Path,
    book_title: Optional[str] = None,
) -> Path:
    """Export translated segments to a clean Markdown file for reading or diffing."""
    lines: List[str] = []
    if book_title:
        lines.append(f"# {book_title}")
        lines.append("")

    prev_part: Optional[str] = None
    for seg in segments:
        sid = seg["seg_id"]
        if sid not in translated_segs:
            continue
        part_href = seg.get("part_href")
        if prev_part is not None and part_href != prev_part:
            lines.append("---")
            lines.append("")
        elif seg.get("is_scene_break_before") and lines:
            lines.append("---")
            lines.append("")
        prev_part = part_href

        md_text = _inline_xhtml_to_markdown(translated_segs[sid])
        if not md_text:
            continue

        seg_type = seg.get("seg_type", "narration")
        source_tag = seg.get("source_tag", "p")
        if seg_type == "heading":
            if source_tag == "h1":
                prefix = "# " if not book_title else "## "
            elif source_tag == "h3" or re.match(r"^[0-9]+$", md_text):
                prefix = "### "
            else:
                prefix = "## "
            lines.append(f"{prefix}{md_text}")
        else:
            lines.append(md_text)
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_md


def rebuild_epub(
    source_epub: Path,
    manifest_path: Path,
    translated_segs: Dict[str, str],
    out_epub: Path,
    book_title: str = "Translated Book (LTR)",
    pilot_only: bool = True,
    target_lang: str = "en",
    toc_overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compile a valid LTR EPUB with dynamic OPF & TOC translation and 100% asset verification."""
    target_lang = target_lang.lower()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parts_meta: Dict[str, Any] = manifest["parts"]
    pilot_part_set = set(parts_meta.keys())

    all_asset_flags: List[QAFlag] = []
    rebuilt_files: Dict[str, bytes] = {}
    verified_parts: List[str] = []

    with zipfile.ZipFile(source_epub, "r") as zin:
        opf_path = discover_opf_path(zin)
        opf_dir = posixpath.dirname(opf_path)
        css_zip_path = _resolve_zip_path(opf_dir, "Styles/ltr_reader.css")

        for full_path, part_skel in parts_meta.items():
            src_bytes = zin.read(full_path)
            css_rel = _relative_href(full_path, css_zip_path)
            new_bytes = rebuild_xhtml_part(
                src_bytes=src_bytes,
                part_skeleton=part_skel,
                translated_segs=translated_segs,
                book_title=book_title,
                target_lang=target_lang,
                css_rel_href=css_rel,
            )
            flags = verify_rebuilt_xhtml_assets(src_bytes, new_bytes, full_path)
            all_asset_flags.extend(flags)
            rebuilt_files[full_path] = new_bytes
            verified_parts.append(full_path)

        if all_asset_flags:
            raise RuntimeError(f"Asset verification failed: {all_asset_flags}")

        opf_doc = parse_xhtml_bytes(zin.read(opf_path))
        for lang_el in opf_doc.xpath(".//*[local-name()='language']"):
            lang_el.text = target_lang
        for title_el in opf_doc.xpath(".//*[local-name()='title']"):
            title_el.text = book_title

        spine_el = opf_doc.xpath(".//*[local-name()='spine']")[0]
        spine_el.set("page-progression-direction", "ltr")

        manifest_el = opf_doc.xpath(".//*[local-name()='manifest']")[0]
        css_href_in_opf = _relative_href(opf_path, css_zip_path)
        if not manifest_el.xpath("./*[local-name()='item' and @id='ltr_reader_css']"):
            etree.SubElement(
                manifest_el,
                f"{{{OPF_NS}}}item",
                id="ltr_reader_css",
                href=css_href_in_opf,
                **{"media-type": "text/css"},
            )

        id_to_zip: Dict[str, str] = {}
        ncx_paths: List[str] = []
        nav_paths: List[str] = []
        cover_zip: Optional[str] = None
        for item in manifest_el.xpath("./*[local-name()='item']"):
            iid = item.get("id", "")
            href = item.get("href", "")
            zpath = _resolve_zip_path(opf_dir, href)
            id_to_zip[iid] = zpath
            mtype = item.get("media-type", "")
            props = item.get("properties", "")
            if mtype == "application/x-dtbncx+xml" or zpath.endswith(".ncx"):
                ncx_paths.append(zpath)
            if "nav" in props.split() or posixpath.basename(zpath).lower() == "nav.xhtml":
                nav_paths.append(zpath)
            if "cover" in posixpath.basename(zpath).lower() and zpath.endswith((".xhtml", ".html")):
                cover_zip = zpath

        keep_zip_paths: Optional[set] = None
        if pilot_only:
            keep_zip_paths = set(pilot_part_set)
            if cover_zip:
                keep_zip_paths.add(cover_zip)
            for itemref in list(spine_el.xpath("./*[local-name()='itemref']")):
                zpath = id_to_zip.get(itemref.get("idref", ""), "")
                if zpath not in keep_zip_paths:
                    spine_el.remove(itemref)

        part_headings = _collect_part_headings(parts_meta, translated_segs)
        if toc_overrides:
            for k, v in toc_overrides.items():
                part_headings[_resolve_zip_path(opf_dir, k) if not k.startswith(opf_dir) else k] = v

        toc_updated: List[str] = []
        for ncx_z in ncx_paths:
            if ncx_z in zin.namelist():
                rebuilt_files[ncx_z] = _rewrite_toc_ncx(
                    zin.read(ncx_z), ncx_z, part_headings, keep_zip_paths, book_title, target_lang
                )
                toc_updated.append(ncx_z)
        for nav_z in nav_paths:
            if nav_z in zin.namelist():
                rebuilt_files[nav_z] = _rewrite_nav_xhtml(
                    zin.read(nav_z), nav_z, part_headings, keep_zip_paths, book_title, target_lang
                )
                toc_updated.append(nav_z)

        new_opf_bytes = etree.tostring(opf_doc, xml_declaration=True, encoding="UTF-8")

        out_epub.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_epub, "w") as zout:
            if "mimetype" in zin.namelist():
                zout.writestr("mimetype", zin.read("mimetype"), compress_type=zipfile.ZIP_STORED)
            else:
                zout.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)

            zout.writestr(css_zip_path, LTR_READER_CSS.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)

            for item in zin.infolist():
                if item.filename == "mimetype" or item.filename == css_zip_path:
                    continue
                if item.filename == opf_path:
                    zout.writestr(item.filename, new_opf_bytes, compress_type=zipfile.ZIP_DEFLATED)
                elif item.filename in rebuilt_files:
                    zout.writestr(item.filename, rebuilt_files[item.filename], compress_type=zipfile.ZIP_DEFLATED)
                else:
                    zout.writestr(item.filename, zin.read(item.filename), compress_type=zipfile.ZIP_DEFLATED)

    return {
        "out_epub": str(out_epub),
        "opf_path": opf_path,
        "target_lang": target_lang,
        "pilot_only": pilot_only,
        "verified_parts": verified_parts,
        "toc_updated": toc_updated,
        "translated_toc_headings": part_headings,
        "asset_flags": [],
        "size_bytes": out_epub.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild translated chunks into a lossless LTR EPUB.")
    ap.add_argument("--source-epub", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--translated-xml", required=True, nargs="+", type=Path)
    ap.add_argument("--out-epub", required=True, type=Path)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--title", default="Translated Book (LTR)")
    ap.add_argument("--full-book", action="store_true", help="Keep all original spine items (default: pilot_only)")
    args = ap.parse_args()

    translated: Dict[str, str] = {}
    for p in args.translated_xml:
        _, segs = parse_translated_chunk_xml(p.read_text(encoding="utf-8"))
        translated.update(segs)

    res = rebuild_epub(
        source_epub=args.source_epub,
        manifest_path=args.manifest,
        translated_segs=translated,
        out_epub=args.out_epub,
        book_title=args.title,
        pilot_only=not args.full_book,
        target_lang=args.lang,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
