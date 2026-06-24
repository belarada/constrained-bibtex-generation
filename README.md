# Constrained BibTeX Generation with SynCode

A Lark grammar for BibTeX, used together with [SynCode](https://github.com/uiuc-focal-lab/syncode) to force a language model's decoding - not just its prompting,  to stay inside valid BibTeX syntax. Built for a UIUC research internship project on grammar-constrained generation.

## Why

LLMs are decent at producing BibTeX, but unconstrained generation can drift: unbalanced braces, missing keys, stray prose around the entry, hallucinated field syntax. Prompting helps but doesn't guarantee anything. This project instead encodes BibTeX as a formal grammar and uses SynCode to mask the model's vocabulary at every decoding step, so only grammatically valid continuations are even considered.

The repo has three parts:
- a **grammar** (`bibtex.lark`) that defines what valid BibTeX looks like,
- a **generation script** (`bibtex_syncode.py`) that wires that grammar into SynCode for a few concrete prompts,
- a **benchmark** (`benchmark.py`) that compares constrained vs. unconstrained generation on the same model across several prompt styles.

## How it works

**The grammar (`bibtex.lark`)** is a Lark LALR(1) grammar with two start symbols:
- `one_item` - a single entry, used as the default start symbol for SynCode during generation.
- `bibtex` (`item*`) - a full file of zero or more entries, used to validate complete `.bib` files or generated output.

It covers all standard entry types (`@article`, `@book`, `@inproceedings`, `@phdthesis`, `@techreport`, `@misc`, etc.), `@string`/`@preamble`/`@comment` entries, brace- and quote-delimited values, nested braces (e.g. `{A Study of {Nested} Braces}`), string concatenation with `#`, and LaTeX escapes. A few rules exist specifically to make life easier for SynCode's incremental/prefix parsing - for example `field_name` also accepts a bare entry-type keyword, since a partially-decoded word like `booktitle` can momentarily lex as `BOOK` + `title`.

**The SynCode wrapper (`bibtex_syncode.py`)** loads the grammar, spins up a `Syncode` engine in `grammar_strict` mode for a HuggingFace model, and exposes:
- `generate(prompt)` → `(text, fallback_detected)`
- `generate_and_validate(prompt)` - generates, then re-validates the output against the `bibtex` start rule with a separate Lark parser, and reports whether SynCode silently fell back to unconstrained decoding.

It ships with three example prompts (an `@article` on LLM security, an `@inproceedings` on transformer architectures, and an `@book` entry for Sutton & Barto's RL textbook), plus a commented-out set of intentionally vaguer versions used to stress-test how smaller models behave with looser instructions.

**The benchmark (`benchmark.py`)** runs a 4×2 prompt matrix - `vague`, `task_specific`, `constrained_instruction`, `template_guided` - through both constrained (SynCode) and unconstrained (plain `model.generate`) decoding on the same model, and scores each output on:

| Metric | What it measures |
|---|---|
| `grammatical_validity` | Parses cleanly against the `bibtex` grammar |
| `structural_completeness` | Has an entry type, a citation key, and balanced braces/parens |
| `field_completeness` | Fraction of the prompt's required fields actually present |
| `fallback` | SynCode reported falling back to unconstrained decoding |

Results print as a summary table and are saved to `results/benchmark_results.csv` (one row per prompt x mode, including the raw output and parse error if any).

## Repository structure

```
.
├── bibtex.lark               # BibTeX grammar (Lark, LALR(1))
├── bibtex_syncode.py         # SynCode wrapper + 3 example prompts
├── benchmark.py              # Constrained vs. unconstrained benchmark (8 prompts)
├── test_bibtex.py            # unittest suite for the grammar
├── requirements.txt          # Pinned dependencies (torch, transformers, syncode, lark-parser, ...)
├── report.pdf                # Write-up for the internship project
└── .gitignore
```

## Installation

```bash
git clone https://github.com/belarada/constrained-bibtex-generation.git
cd constrained-bibtex-generation
pip install -r requirements.txt
```

The pinned requirements include CUDA-specific packages (`nvidia-*`, `cuda-*`); 
## Usage

### Run the example prompts

```bash
python bibtex_syncode.py
```

This loads `bibtex.lark`, initializes SynCode with the default model (`HuggingFaceTB/SmolLM2-360M-Instruct`), runs the three built-in prompts, and prints the generated BibTeX for each along with grammar validation results and whether SynCode fell back to unconstrained decoding.

Useful flags:

```bash
# Different model / device / generation length
python bibtex_syncode.py --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --max-new-tokens 200

# Just check that the grammar builds valid LALR(1) tables, no model needed
python bibtex_syncode.py --dry-run

# Validate an existing .bib file against the grammar, no model needed
python bibtex_syncode.py --validate path/to/file.bib

# Verbose / debug logging
python bibtex_syncode.py --verbose
```

### Run the benchmark

```bash
# Constrained generation only
python benchmark.py --mode constrained

# Constrained vs. unconstrained, same model
python benchmark.py --mode both --model HuggingFaceTB/SmolLM2-360M-Instruct --device cpu --max-new-tokens 120
```

This prints a comparison table and writes full results (including raw outputs) to `--csv` (default `results/benchmark_results.csv`).

### Run the tests

```bash
python -m unittest test_bibtex.py
```

The suite checks plain articles and books, mixed quote/brace values, nested braces, LaTeX escapes and math, multiple entries per file, every standard entry type, and a few real-world BibTeX entries pulled from an actual paper set.

## Notes on the grammar design

A few non-obvious choices, mostly driven by how SynCode parses token-by-token rather than whole strings at once:

- **Two start symbols.** Generation uses `one_item` (a single entry) so SynCode doesn't need to predict file-level structure; full-file validation uses `bibtex` (`item*`).
- **Citation keys can lex as `IDENTIFIER`.** A key like `Smith2020` is ambiguous between `CITE_KEY` and `IDENTIFIER` depending on what's been seen so far, so `cite_key` accepts both.
- **Field names can swallow entry-type keywords.** `field_name` allows a `standard_type` token (optionally followed by an `IDENTIFIER`) so that partially-typed field names like `booktitle` don't get rejected mid-generation.
- **Token priorities matter for overlapping keywords** (e.g. `book` vs. `booklet`) — see the `.N` priority suffixes on the entry-type tokens.

## Limitations / possible next steps

- The example model (`SmolLM2-360M-Instruct`) is small; results will look different with larger instruction-tuned models.
- `field_completeness` is a simple presence check on field names, not a semantic check on field *content* (e.g. it won't catch a `year` field containing a non-numeric value).
- The benchmark currently runs one generation per prompt; averaging over multiple samples/seeds would give more reliable numbers.

## Acknowledgments

Built on top of [SynCode](https://github.com/uiuc-focal-lab/syncode) (UIUC Focal Lab), a grammar-constrained decoding framework for LLMs, and [Lark](https://github.com/lark-parser/lark) for grammar parsing. See `report.pdf` for the full write-up.
