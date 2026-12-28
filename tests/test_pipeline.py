"""Self-contained multi-language unit & integration test suite for literary-epub-translator.

Builds synthetic EPUBs (Vertical Japanese, Horizontal Japanese, and English) in temporary
directories so every test runs cleanly with zero external or copyrighted book files.
Runnable with either `python tests/test_pipeline.py` or `pytest`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from literary_epub_translator.epub_extract import is_ateji_ruby, serialize_paragraph
from literary_epub_translator.epub_rebuild import discover_opf_path
from literary_epub_translator.prompt_builder import build_pass1_prompt, build_surgical_edit_prompt
from literary_epub_translator.qa_linter import RE_AI_SLOP_EN, run_chapter_qa
from literary_epub_translator.run_book import (
    init_config_dir,
    inspect_epub_spine,
    run_book_pipeline,
    split_prefix_suffix,
)

PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _create_synthetic_vertical_jp_epub(out_path: Path) -> Path:
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        '  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>\n'
        '</container>\n'
    )
    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        '    <dc:identifier id="uid">urn:uuid:synthetic-vrtl-001</dc:identifier>\n'
        '    <dc:title>灰の都の記録</dc:title><dc:language>ja</dc:language>\n'
        '  </metadata>\n'
        '  <manifest>\n'
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>\n'
        '    <item id="nav" href="Text/nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
        '    <item id="p1" href="Text/part0001.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="p2" href="Text/part0002.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="css" href="Styles/vertical.css" media-type="text/css"/>\n'
        '    <item id="img1" href="Images/scene01.png" media-type="image/png"/>\n'
        '  </manifest>\n'
        '  <spine toc="ncx" page-progression-direction="rtl"><itemref idref="p1"/><itemref idref="p2"/></spine>\n'
        '</package>\n'
    )
    toc_ncx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        '  <docTitle><text>灰の都の記録</text></docTitle>\n'
        '  <navMap><navPoint id="np1" playOrder="1"><navLabel><text>第一章 灰の門</text></navLabel>'
        '<content src="Text/part0001.xhtml"/></navPoint></navMap>\n'
        '</ncx>\n'
    )
    nav_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/ops" xml:lang="ja">\n'
        '<head><title>目次</title></head><body><nav epub:type="toc" id="toc"><h1>目次</h1><ol>'
        '<li><a href="part0001.xhtml">第一章 灰の門</a></li></ol></nav></body></html>\n'
    )
    part1_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="ja" class="vrtl">\n'
        '<head><title>灰の都の記録</title><link rel="stylesheet" type="text/css" href="../Styles/vertical.css"/></head>\n'
        '<body class="p-text"><div class="main">\n'
        '  <p class="font-1em20">第一章 灰の門</p>\n'
        '  <p>１</p>\n'
        '  <p>　レンは<ruby>瞼<rt>まぶた</rt></ruby>を閉じ、<ruby>契約印<rt>しるし</rt></ruby>の熱を感じた。</p>\n'
        '  <p>　</p>\n'
        '  <p>「待って――<span class="em-sesame">本当に</span>行くつもりか？」</p>\n'
        '  <p>　<ruby>結果<rt>ゲームオーバー</rt></ruby>を恐れる余裕はなかった。</p>\n'
        '</div></body></html>\n'
    )
    part2_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="ja" class="vrtl">\n'
        '<head><title>挿絵</title></head><body><div class="main"><img src="../Images/scene01.png" alt="scene"/></div></body></html>\n'
    )
    with zipfile.ZipFile(out_path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml.encode("utf-8"))
        zf.writestr("OEBPS/content.opf", opf_xml.encode("utf-8"))
        zf.writestr("OEBPS/toc.ncx", toc_ncx.encode("utf-8"))
        zf.writestr("OEBPS/Text/nav.xhtml", nav_xhtml.encode("utf-8"))
        zf.writestr("OEBPS/Text/part0001.xhtml", part1_xhtml.encode("utf-8"))
        zf.writestr("OEBPS/Text/part0002.xhtml", part2_xhtml.encode("utf-8"))
        zf.writestr("OEBPS/Styles/vertical.css", b"html { writing-mode: vertical-rl; }")
        zf.writestr("OEBPS/Images/scene01.png", PNG_1X1)
    return out_path


def _create_synthetic_english_epub(out_path: Path) -> Path:
    """Create a standard horizontal English EPUB to verify non-Japanese multi-language support."""
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        '  <rootfiles><rootfile full-path="EPUB/package.opf" media-type="application/oebps-package+xml"/></rootfiles>\n'
        '</container>\n'
    )
    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        '    <dc:identifier id="uid">urn:uuid:synthetic-en-001</dc:identifier>\n'
        '    <dc:title>The Glass Harbor</dc:title><dc:language>en-US</dc:language>\n'
        '  </metadata>\n'
        '  <manifest>\n'
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
        '    <item id="ch1" href="xhtml/ch01.xhtml" media-type="application/xhtml+xml"/>\n'
        '    <item id="icon" href="images/mark.png" media-type="image/png"/>\n'
        '  </manifest>\n'
        '  <spine page-progression-direction="ltr"><itemref idref="ch1"/></spine>\n'
        '</package>\n'
    )
    nav_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/ops" xml:lang="en">\n'
        '<head><title>Contents</title></head><body><nav epub:type="toc" id="toc"><h1>Table of Contents</h1><ol>'
        '<li><a href="xhtml/ch01.xhtml">Chapter 1: Fog Over the Pier</a></li></ol></nav></body></html>\n'
    )
    ch1_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">\n'
        '<head><title>The Glass Harbor</title></head><body>\n'
        '  <h1>Chapter 1: Fog Over the Pier</h1>\n'
        '  <h2>I</h2>\n'
        '  <p>Rain fell steadily across the stone quay as the lantern swung.<img src="../images/mark.png" alt="mark"/></p>\n'
        '  <p>"Wait—did you hear the bell?" she asked quietly.</p>\n'
        '  <h3>Field Note</h3>\n'
        '  <p>The tide withdrew before dawn, leaving salt along the iron steps.</p>\n'
        '</body></html>\n'
    )
    with zipfile.ZipFile(out_path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml.encode("utf-8"))
        zf.writestr("EPUB/package.opf", opf_xml.encode("utf-8"))
        zf.writestr("EPUB/nav.xhtml", nav_xhtml.encode("utf-8"))
        zf.writestr("EPUB/xhtml/ch01.xhtml", ch1_xhtml.encode("utf-8"))
        zf.writestr("EPUB/images/mark.png", PNG_1X1)
    return out_path


def test_ruby_ateji_and_em_dot() -> None:
    p = etree.fromstring(
        '<p xmlns="http://www.w3.org/1999/xhtml">'
        '「<ruby>結果<rt>ゲームオーバー</rt></ruby>と<ruby>瞼<rt>まぶた</rt></ruby>と'
        '<span class="em-sesame">本気で</span><ruby>契約印<rt>しるし</rt></ruby>」'
        "</p>".encode("utf-8")
    )
    xml_out, _, imgs, has_ateji = serialize_paragraph(p, overrides={("契約印", "しるし")})
    assert has_ateji is True
    assert '<ateji base="結果" reading="ゲームオーバー"/>' in xml_out
    assert '<ateji base="契約印" reading="しるし"/>' in xml_out
    assert "瞼" in xml_out and "まぶた" not in xml_out
    assert "<em-dot>本気で</em-dot>" in xml_out
    assert imgs == []
    assert is_ateji_ruby("瞼", "まぶた", set()) is False
    assert is_ateji_ruby("結果", "ゲームオーバー", set()) is True


def test_scoped_forbidden_term_and_slop() -> None:
    src = {
        "c01_0001": ("narration", "おとぎ話に出てくるような古い森だった。"),
        "c01_0002": ("narration", "灰の都の門がゆっくりと開いた。"),
    }
    tgt = {
        "c01_0001": "It was an ancient forest straight out of Gray City tales.",
        "c01_0002": "The gates of Gray City slowly opened.",
    }
    glossary = [
        {
            "src_canonical": "灰の都",
            "en_canonical": "Ashen Capital",
            "enforce_exact": True,
            "forbidden_translations": ["Gray City"],
        }
    ]
    flags, _ = run_chapter_qa(src, tgt, glossary, [], target_lang="en", source_lang="ja")
    forb = [(f.seg_id, f.code) for f in flags if f.code == "FORBIDDEN_TERM"]
    assert forb == [("c01_0002", "FORBIDDEN_TERM")]
    assert RE_AI_SLOP_EN["filler_of"].search("his last sliver of sanity") is not None


def test_multi_script_qa_em_dash_and_bowdlerization() -> None:
    # 1. Narration em-dash spam vs proportional dialogue dashes
    src_dash = {
        "d1": ("narration", "Cold wind swept past the silent courtyard."),
        "d2": ("narration", "He stopped and stared down the dark lane."),
        "d3": ("dialogue", '"Wait—that cannot be—"'),
    }
    tgt_dash = {
        "d1": "Soğuk rüzgar — keskin ve acımasız — avludan geçti.",
        "d2": "Durdu — donakaldı — ileri baktı.",
        "d3": '"Bekle—bu olamaz—"',
    }
    flags_dash, metrics_dash = run_chapter_qa(src_dash, tgt_dash, [], [], target_lang="tr", source_lang="en")
    assert "SLOP_RATE_NARRATION_EM_DASH" in {f.code for f in flags_dash}
    assert "SLOP_DIALOGUE_EM_DASH_EXCESS" not in {f.code for f in flags_dash}
    assert metrics_dash["source_lang"] == "en"

    # 2. Korean source script leak detection
    flags_ko, _ = run_chapter_qa({"k1": ("narration", "차가운 밤이었다.")}, {"k1": "Soğuk bir geceydi. 테스트"}, [], [], target_lang="tr", source_lang="ko")
    assert "SOURCE_SCRIPT_LEAK" in {f.code for f in flags_ko}

    # 3. Visceral bowdlerization + JP leak + EN leak in Turkish
    src_tr = {
        "t1": ("narration", "レンは内臓を抉られる激痛に呻いた。"),
        "t2": ("dialogue", "「契約印のことは誰にも言えないんだ──！」"),
    }
    bad_tr = {
        "t1": "Ren ağır zarar gördü ve kırmızı sıvı aktı. テスト",
        "t2": '"Contract Stamp hakkında the truth was too dark to say—!"',
    }
    glossary_tr = [{"src_canonical": "契約印", "tr_canonical": "Ahit Mührü", "enforce_exact": True, "forbidden_translations": ["Contract Stamp"]}]
    flags_tr, _ = run_chapter_qa(src_tr, bad_tr, glossary_tr, [], target_lang="tr", source_lang="ja")
    assert {"SOURCE_SCRIPT_LEAK", "BOWDLERIZATION_EUPHEMISM", "EN_PHRASE_LEAK", "GLOSSARY_MISS", "FORBIDDEN_TERM"} <= {
        f.code for f in flags_tr
    }


def test_english_epub_auto_detect_to_turkish_and_resume() -> None:
    """Verify non-Japanese English EPUB auto-detection, dialogue classification, zero-config TR build, and resume."""
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        epub = _create_synthetic_english_epub(td_path / "glass_harbor_en.epub")

        with zipfile.ZipFile(epub) as zf:
            assert discover_opf_path(zf) == "EPUB/package.opf"

        spine = inspect_epub_spine(epub)
        assert len(spine) == 1
        assert spine[0]["source_lang"] == "en"
        assert spine[0]["layout"] == "horizontal-ltr"
        assert spine[0]["paragraphs"] == 6

        work_dir = td_path / "work_en_tr"
        out_epub = td_path / "out_tr.epub"
        out_md = td_path / "out_tr.md"

        res1 = run_book_pipeline(
            epub_path=epub,
            work_dir=work_dir,
            out_epub=out_epub,
            source_lang="auto",
            target_lang="tr",
            mode="translate",
            provider="mock",
            chapter_id="ch01",
            book_title="Cam Liman",
            export_md=out_md,
        )
        assert out_epub.exists() and out_md.exists()
        assert res1["source_lang"] == "en"
        assert res1["target_lang"] == "tr"
        assert res1["qa_metrics"]["parity_ok"] is True
        assert res1["rebuild"]["asset_flags"] == []
        assert res1["chunks_executed_this_run"] == 2

        segs = json.loads((work_dir / "segments.json").read_text(encoding="utf-8"))
        assert segs[3]["seg_type"] == "dialogue"  # '"Wait—did you hear the bell?"'

        with zipfile.ZipFile(out_epub) as zout:
            ch1_str = zout.read("EPUB/xhtml/ch01.xhtml").decode("utf-8")
            nav_str = zout.read("EPUB/nav.xhtml").decode("utf-8")
            assert "<h1" in ch1_str and "<h2" in ch1_str and "<h3" in ch1_str
            assert "../images/mark.png" in ch1_str
            assert "İçindekiler" in nav_str and "Bölüm Başlığı" in nav_str

        # Verify source-language prompt adaptation (English -> Turkish should NOT inject Japanese SOV text)
        p_en_tr = build_pass1_prompt(
            ROOT / "prompts" / "pass1_translator_tr.xml", None, None, {}, "<source_chunk/>", [], source_lang="en", target_lang="tr"
        )
        assert "İngilizce" in p_en_tr and "yakuwarigo" not in p_en_tr

        # Checkpoint resume executes zero new chunks
        res2 = run_book_pipeline(
            epub_path=epub, work_dir=work_dir, out_epub=out_epub, source_lang="auto", target_lang="tr", provider="mock", chapter_id="ch01"
        )
        assert res2["chunks_executed_this_run"] == 0


def test_vertical_jp_epub_and_surgical_edit_en_tr() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        epub = _create_synthetic_vertical_jp_epub(td_path / "vertical_jp.epub")

        spine = inspect_epub_spine(epub)
        assert spine[0]["source_lang"] == "ja" and spine[0]["layout"] == "vertical-rl"

        p, s = split_prefix_suffix("SYS\n<!-- === END CACHE BREAKPOINT === -->\nUSR")
        assert p == "SYS" and s == "USR"

        # 1. Direct JP->TR translate + MD export
        out_tr = td_path / "out_tr.epub"
        out_tr_md = td_path / "out_tr.md"
        res_tr = run_book_pipeline(
            epub_path=epub,
            work_dir=td_path / "work_tr",
            out_epub=out_tr,
            glossary_path=ROOT / "examples" / "glossary.example.json",
            voice_matrix_path=ROOT / "examples" / "voice_matrix.example.yaml",
            source_lang="auto",
            target_lang="tr",
            provider="mock",
            chapter_id="ch01",
            book_title="Kül Başkenti Kayıtları",
            export_md=out_tr_md,
        )
        assert res_tr["source_lang"] == "ja" and res_tr["qa_metrics"]["parity_ok"] is True
        assert "---" in out_tr_md.read_text(encoding="utf-8")
        with zipfile.ZipFile(out_tr) as zout:
            p1 = zout.read("OEBPS/Text/part0001.xhtml").decode("utf-8")
            assert 'xml:lang="tr"' in p1 and 'class="hltr"' in p1

        # 2. Surgical Edit EN & TR + verify Japanese craft notes & human-localization rule injected
        human_en = td_path / "human_en.txt"
        human_en.write_text("Chapter 1\n\n1\n\nRen closed his eyes.\n", encoding="utf-8")
        res_edit_en = run_book_pipeline(
            epub_path=epub,
            work_dir=td_path / "work_surg_en",
            out_epub=td_path / "out_surg_en.epub",
            target_lang="en",
            mode="surgical-edit",
            human_draft_path=human_en,
            provider="mock",
            chapter_id="ch01",
        )
        assert res_edit_en["mode"] == "surgical-edit" and res_edit_en["qa_metrics"]["parity_ok"] is True
        assert (td_path / "work_surg_en" / "edit_logs" / "ch01_chunk01_edit_log.txt").exists()

        p_en = build_surgical_edit_prompt(
            ROOT / "prompts" / "surgical_human_editor_en.xml", None, None, {}, "<source_chunk/>", "draft", source_lang="ja", target_lang="en"
        )
        p_tr = build_surgical_edit_prompt(
            ROOT / "prompts" / "surgical_human_editor_tr.xml", None, None, {}, "<source_chunk/>", "taslak", source_lang="ja", target_lang="tr"
        )
        assert "INTENTIONAL HUMAN LOCALIZATION" in p_en and "yakuwarigo" in p_en
        assert "BİLİNÇLİ İNSAN YERELLEŞTİRMESİNE SAYGI DUY" in p_tr and "SOV" in p_tr


def test_init_config_and_cli_commands() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        cfg_dir = td_path / "my_book_cfg"
        res1 = init_config_dir(cfg_dir)
        assert len(res1["created"]) == 2 and res1["skipped"] == []
        res2 = init_config_dir(cfg_dir, force=False)
        assert len(res2["skipped"]) == 2

        epub = _create_synthetic_english_epub(td_path / "cli_en.epub")
        r_list = subprocess.run(
            [sys.executable, "-m", "literary_epub_translator", "--epub", str(epub), "--list-parts"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        parts_payload = json.loads(r_list.stdout)
        assert parts_payload[0]["source_lang"] == "en"

        r_help = subprocess.run(
            [sys.executable, "-m", "literary_epub_translator", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--source-lang" in r_help.stdout and "--export-md" in r_help.stdout


def test_cjk_target_ratios() -> None:
    src = {"s": ("narration", "The little red boat went around the island and came back to the pier.")}
    for lang, line in (
        ("zh", "小红船绕过小岛之后回到了原来的码头。"),
        ("ja", "小さな赤い船は島を回って元の桟橋に戻ってきた。"),
        ("ko", "작고붉은배가섬을돌아원래의부두로돌아왔다."),
    ):
        for text, expected in ((line, None), (line[:2], "LOW_OMISSION"), (line * 6, "HIGH_EXPANSION")):
            flags, _ = run_chapter_qa(src, {"s": text}, [], [], source_lang="en", target_lang=lang)
            ratios = [f.code for f in flags if f.code.startswith("LENGTH_RATIO_")]
            assert ratios == ([f"LENGTH_RATIO_{expected}"] if expected else []), (lang, ratios)
    same = {"s": ("narration", "どこまでも広がる静かな海を赤い小さな船がゆっくりと進んでいく。")}
    flags, _ = run_chapter_qa(same, {"s": same["s"][1]}, [], [], source_lang="ja", target_lang="ja")
    assert not any(f.code.startswith("LENGTH_RATIO_") for f in flags)


def test_quote_continuations() -> None:
    def issues(*paragraphs: str) -> set:
        src = {str(i): ("dialogue", "Hello") for i in range(len(paragraphs))}
        tgt = dict(zip(src, paragraphs))
        flags, _ = run_chapter_qa(src, tgt, [], [], source_lang="en")
        return {(f.seg_id, f.code) for f in flags if "QUOTE" in f.code or f.code == "UNBALANCED_GUILLEMETS"}

    for opening, closing in [('"', '"'), ("“", "”"), ("«", "»"), ("„", "“")]:
        assert not issues(opening + "One", opening + "Two", opening + "Three" + closing)
        assert issues(opening + "Missing")
        assert issues(opening + "Missing", "Interruption", opening + "OK" + closing)
    assert ("0", "UNBALANCED_CURLY_QUOTES") in issues("“Missing", '"Different"')
    assert ("0", "UNBALANCED_STRAIGHT_QUOTES") in issues('"One', '"Two')


def test_turkish_glossary_and_inline_tags() -> None:
    src = {"s": ("narration", "light")}

    def codes(target: str, **opts) -> set:
        term = {"src_canonical": "light", "tr_canonical": "ışık", **opts}
        flags, _ = run_chapter_qa(src, {"s": target}, [term], [], source_lang="en", target_lang="tr")
        return {f.code for f in flags}

    assert "GLOSSARY_MISS" not in codes("IŞIK")
    assert "GLOSSARY_MISS" in codes("İŞİK")
    assert "GLOSSARY_MISS" in codes("IŞIK", case_sensitive=True)
    assert "GLOSSARY_MISS" not in codes("İZ", tr_acceptable=["iz"])
    assert "GLOSSARY_MISS" not in codes("I\u0307Z", tr_acceptable=["iz"])
    assert "GLOSSARY_MISS" in codes("IZ", tr_acceptable=["iz"])
    assert "FORBIDDEN_TERM" not in codes("IŞIK", forbidden_translations=["işik"])
    assert "FORBIDDEN_TERM" in codes("IŞIK", forbidden_translations=["ışık"])
    for tag in ("em", "i", "span", "b", "strong"):
        assert ("DISALLOWED_INLINE_TAG" in codes(f"<{tag}>ışık</{tag}>")) == (tag not in {"em", "i"})


if __name__ == "__main__":
    test_cjk_target_ratios()
    test_quote_continuations()
    test_turkish_glossary_and_inline_tags()
    test_ruby_ateji_and_em_dot()
    test_scoped_forbidden_term_and_slop()
    test_multi_script_qa_em_dash_and_bowdlerization()
    test_english_epub_auto_detect_to_turkish_and_resume()
    test_vertical_jp_epub_and_surgical_edit_en_tr()
    test_init_config_and_cli_commands()
    print("ALL MULTI-LANGUAGE OSS TESTS PASSED (9/9)")
