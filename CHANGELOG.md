# Changelog

## 0.1.0 — 2026-12-27

- Initial open-source release of `literary-epub-translator`.
- Multi-language EPUB pipeline (`--source-lang auto|ja|en|zh|ko|de|fr|es|ru|...`, `--target-lang en|tr|...`) with automatic OPF/script source-language detection and auto-calibrated chunk sizing.
- Lossless 1:1 `<seg id>` extraction & LTR EPUB rebuild preserving `<p>`, `<h1>`/`<h2>`/`<h3>`, inline/full-page images, SVG `<image>`, scene breaks, `toc.ncx`, and EPUB3 `nav.xhtml`.
- First-class Japanese EPUB support built in: vertical-RL (`vrtl`) to horizontal-LTR conversion, smart `<ruby>` furigana stripping vs `<ateji>` preservation, `<em-dot>` conversion, and direct SOV `JP -> TR` prompts.
- Two translation modes: 2-pass literary `translate` and preservation-first `surgical-edit` (respecting deliberate, coherent human localization choices with auditable `<edit_log>`).
- Zero-config CLI ergonomics (`--list-parts`, `--init-config`, `--export-md`, atomic checkpoint/resume) and 8-gate deterministic Python QA.
