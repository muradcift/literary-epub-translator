# literary-epub-translator

Literary-first multi-language EPUB translator and preservation-first surgical editor (`--source-lang auto|ja|en|zh|ko|de|fr|es|ru|...` -> `--target-lang en|tr|...`) with lossless EPUB reconstruction.

## Use with an AI Agent

Paste this into any coding agent (Claude Code, Codex, OpenCode, Antigravity, Cursor) inside a working folder with your EPUB:

```text
Set up literary-epub-translator from https://github.com/muradcift/literary-epub-translator, read its AGENTS.md, and translate book.epub to Turkish.
```

*(For surgical editing over an existing human translation: `...read its AGENTS.md, and run a preservation-first surgical edit on human_ch03.txt against book.epub.`)*

## Why

Most LLM book translators break EPUB structure, flatten character voices, or turn human prose into generic AI slop. `literary-epub-translator` fixes this with a lean, verifiable pipeline:

- **Lossless EPUB round-trip:** 1:1 `<seg id>` extraction across `<p>` and `<h1>`–`<h3>`; preserves every `<img>`, SVG `<image>`, scene break, `toc.ncx`, and EPUB3 `nav.xhtml`.
- **Any language, zero config:** Auto-detects source language and chunk size; `--glossary` and `--voice-matrix` are optional (`--init-config` scaffolds them on demand).
- **Japanese built in:** Automatically converts vertical-RL (`vrtl`) to horizontal-LTR, strips ordinary `<ruby>` furigana while keeping authorial `<ateji>`, converts `<em-dot>`, and supports direct SOV `JP -> TR` without English pivoting.
- **Two modes:** 2-pass literary `translate` (Draft -> QA -> Bilingual Editor) and preservation-first `surgical-edit` (keeps coherent human localization choices intact, fixes only genuine source errors/omissions, and writes an `<edit_log>`).
- **8-gate deterministic QA + checkpointing:** Checks parity, script leaks, broken XHTML, image tokens, scoped glossary rules, bowdlerization, em-dash spam, and AI clichés; resumes cleanly per chunk and optionally exports Markdown (`--export-md`).

## Install

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e .
python tests/test_pipeline.py   # self-contained synthetic EPUB tests (0 external books)
```

## Quick Start

```bash
# 1. Inspect spine, detected source language, and layout
epub-translate --epub book.epub --list-parts

# 2. Optional: create starter glossary.json & voice_matrix.yaml
epub-translate --init-config config

# 3. Translate any EPUB (providers: gemini | anthropic | openai | mock)
export GEMINI_API_KEY="your-key"
epub-translate \
  --epub book.epub \
  --work-dir work/book_tr \
  --out-epub out/book_tr.epub \
  --export-md out/book_tr.md \
  --target-lang tr \
  --provider gemini \
  --pass1-model gemini-2.5-flash \
  --pass2-model gemini-2.5-pro \
  --full-book

# 4. Preservation-first surgical edit over an existing human translation
epub-translate \
  --mode surgical-edit \
  --epub original.epub \
  --human-draft human_ch03.txt \
  --work-dir work/ch03_edit \
  --out-epub out/ch03_edit.epub \
  --target-lang en \
  --provider gemini \
  --pass2-model gemini-2.5-pro
```

*(Also runnable as `python -m literary_epub_translator ...`.)*

## License & Copyright

MIT License. This repository contains only generic tooling and synthetic tests—never commit copyrighted EPUBs or translations.
