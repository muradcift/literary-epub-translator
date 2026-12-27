# Agent Guide — `literary-epub-translator`

This repository is an **agent-first, lossless multi-language EPUB translation & surgical editing toolkit**.

## 1. Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e .
python tests/test_pipeline.py   # fast self-contained sanity check
```

## 2. Inspect Before Translating
```bash
epub-translate --epub <book.epub> --list-parts
```
Check the detected `source_lang`, `layout` (`vertical-rl` or `horizontal-ltr`), and chapter part filenames. Optional glossary/voice templates: `epub-translate --init-config config` (omit both flags for zero-config runs).

## 3. Execution Paths

### Path A — Provider API Key Available
Run the end-to-end CLI directly (atomic checkpointing in `work_dir/checkpoint.json` resumes automatically):
```bash
# 2-pass literary translation (any source -> en/tr/...)
epub-translate --epub <book.epub> --work-dir work/run --out-epub out/book.epub --export-md out/book.md \
  --target-lang tr --provider gemini --pass1-model gemini-2.5-flash --pass2-model gemini-2.5-pro --full-book

# Preservation-first surgical edit over an existing human translation
epub-translate --mode surgical-edit --epub <original.epub> --human-draft <human.txt> \
  --work-dir work/edit --out-epub out/edited.epub --export-md out/edited.md \
  --target-lang en --provider gemini --pass2-model gemini-2.5-pro
```

### Path B — No API Key (Native Agent / Sub-Agent Mode)
Run the exact same deterministic pipeline using yourself or sub-agents as the translator/editor:
1. **Extract chunks:** `python -m literary_epub_translator.epub_extract --epub <book.epub> --parts <part1> <part2> --chapter-id ch01 --out-dir work/ch01`
2. **Translate or Edit chunks:** Follow `prompts/pass1_translator_{en|tr}.xml` -> `prompts/pass2_bilingual_editor_{en|tr}.xml` (or `prompts/surgical_human_editor_{en|tr}.xml` for human drafts). Maintain strict 1:1 `<seg id="...">` parity and pass 3–5 prior segment pairs + `rolling_state` between sequential chunks.
3. **Run deterministic QA:** `python -m literary_epub_translator.qa_linter --segments work/ch01/segments.json --translated-xml work/ch01/pass2/*.xml --out-json work/ch01/qa.json --source-lang <src> --target-lang <tgt>`
   - Require `parity_ok: true` and `CRITICAL: 0` before rebuilding.
4. **Rebuild lossless EPUB (+ optional `.md`/`.txt`):** `python -m literary_epub_translator.epub_rebuild --source-epub <book.epub> --manifest work/ch01/manifest.json --translated-xml work/ch01/pass2/*.xml --out-epub out/ch01.epub --lang <tgt>`

## 4. Non-Negotiable Rules
- Never merge, split, drop, or reorder `<seg id="...">` tags.
- Preserve deliberate authorial repetition; never euphemize dark/intense source prose; never dodge ordinary words out of glossary caution.
- In `surgical-edit` mode, preserve coherent human localization choices on merit and check adjacent lines for continuity after every edit.
- Keep user EPUBs, working directories, and translated outputs outside git tracking (never commit copyrighted books).
