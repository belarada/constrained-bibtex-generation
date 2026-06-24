#!/usr/bin/env python3
"""
bibtex_syncode.py
-----------------
Constrained BibTeX generation using SynCode + a Lark LALR(1) grammar.
    - loads bibtex.lark,
    - initializes SynCode,
    - runs three concrete prompts,
    - validates each generated output with the same Lark grammar.

Usage:
    python bibtex_syncode.py

Override model / device:
    python bibtex_syncode.py --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --max-new-tokens 200

Dry-run grammar loading:
    python bibtex_syncode.py --dry-run

Validate an existing .bib file:
    python bibtex_syncode.py --validate path/to/file.bib
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import textwrap
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
log = logging.getLogger(__name__)



# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

GRAMMAR_FILE = Path(__file__).parent / "bibtex.lark"

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"

SYSTEM_PROMPT = (
    "You are a precise academic assistant. "
    "When asked for a BibTeX entry, output ONLY raw BibTeX text. "
    "Do not include prose, markdown fences, notes, or explanations. "
    "Start immediately with '@'."
)


# ---------------------------------------------------------------------------
# Three concrete prompts for the assignment
# ---------------------------------------------------------------------------

PROMPTS: list[tuple[str, str]] = [

    (
        "LLM Security Article",
        (
            "Generate a BibTeX @article entry for a recent paper on LLM security, "
            "covering topics such as prompt injection or jailbreaking. "
            "Use standard short fields only: author, title, journal, year, pages, doi. "
            "Do not include abstract, keywords, URL, notes, or extra text."
        ),
    ),
    (
        "Conference Paper",
        (
            "Create a BibTeX @inproceedings citation for a conference paper by "
            "John Smith and Michael Johnson on efficient transformer architectures "
            "at NeurIPS 2023. "
            "Use standard short fields only: author, title, booktitle, year, pages. "
            "Do not include abstract, keywords, URL, notes, or extra text."
        ),
    ),
    (
        "RL Textbook",
        (
            "Provide a BibTeX @book entry for the reinforcement learning book by "
            "Richard S. Sutton and Andrew G. Barto. Use the citation key SuttonBarto"
            "Use standard short fields only: author, title, publisher, year, edition. "
            "Do not include abstract, keywords, URL, notes, or extra text."
        ),
    ),

#  These are stress testst - I wanted to see how small models would behave with more vague prompts
    # (
    #     "LLM Security Article",
    #     (
    #         "Generate a BibTeX entry for a recent paper on LLM security, "
    #         "covering topics such as prompt injection."
    #     ),
    # ),
    # (
    #     "Conference Paper",
    #     (
    #         "Create a BibTeX citation for a conference paper by authors John Smith "
    #         "and Michael Johnson on efficient transformer architectures at NeurIPS 2023"
    #     ),
    # ),
    # (
    #     "RL Textbook",
    #     (
    #         "Provide the BibTeX entry for the reinforcment learning book by "
    #         "Richard Sutton and Andrew Barto."
    #     ),
    # ),
]


# ---------------------------------------------------------------------------
# Grammar helpers
# ---------------------------------------------------------------------------

def load_grammar(path: Path = GRAMMAR_FILE) -> str:
    """Return the raw grammar string from *path*."""
    if not path.exists():
        raise FileNotFoundError(
            f"Grammar file not found: {path}\n"
            "Make sure bibtex.lark is in the same directory as this script."
        )

    text = path.read_text(encoding="utf-8")
    log.info("Grammar loaded (%d lines, %d chars)", text.count("\n"), len(text))
    return text


def build_validator(grammar: str):
    """Return a Lark parser that validates generated BibTeX strings."""
    try:
        from lark import Lark
    except ImportError:
        raise SystemExit("lark is not installed. Run: pip install lark")

    # We validate generated outputs as full BibTeX files.
    # The grammar also has start: one_item for SynCode generation.
    return Lark(grammar, start="bibtex", parser="lalr")


def validate_bibtex(parser, text: str) -> tuple[bool, str]:
    """
    Parse text with the BibTeX grammar.
    The grammar accepts empty files because bibtex: item*.
    For generated outputs, however, we additionally require at least one '@'
    so that empty output or comments-only output is not counted as success.
    """
    from lark import exceptions as lark_exc

    cleaned = text.strip()

    if not cleaned:
        return False, "Empty output."

    if "@" not in cleaned:
        return False, "Output does not contain a BibTeX entry."

    try:
        parser.parse(cleaned)
        return True, ""
    except lark_exc.UnexpectedToken as exc:
        return False, f"Unexpected token {exc.token!r} at line {exc.line}, col {exc.column}"
    except lark_exc.UnexpectedCharacters as exc:
        return False, f"Unexpected character {exc.char!r} at line {exc.line}, col {exc.column}"
    except lark_exc.ParseError as exc:
        return False, str(exc)


def syn_fallback_seen(logs: str) -> bool:
    """Detect whether SynCode reported fallback to unconstrained decoding."""
    return (
        "Falling back to unconstrained decoding" in logs
        or "Parsing failed!" in logs
    )


# ---------------------------------------------------------------------------
# SynCode wrapper
# ---------------------------------------------------------------------------

class BibTeXSynCode:
    """
    Thin wrapper around SynCode.
    It:
      - loads the Lark grammar once,
      - initializes the constrained LLM,
      - exposes generate() and generate_and_validate().
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        grammar: Optional[str] = None,
        device: str = "cpu",
        max_new_tokens: int = 120,
        parse_output_only: bool = True,
    ) -> None:
        if grammar is None:
            grammar = load_grammar()

        self.grammar = grammar
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._validator = build_validator(grammar)

        log.info("Initialising SynCode (model=%s, device=%s)", model_name, device)

        try:
            from syncode import Syncode  # type: ignore[import]
        except ImportError:
            raise SystemExit("syncode is not installed. Run: pip install syncode")

        self._syn = Syncode(
            model=model_name,
            grammar=grammar,
            parse_output_only=parse_output_only,
            mode="grammar_strict",
            device=device,
            max_new_tokens=max_new_tokens,
        )

        log.info("SynCode ready.")

    # ------------------------------------------------------------------

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> tuple[str, bool]:
        """
        Generate constrained BibTeX for prompt.
        Returns: (generated_text, fallback_detected)
        """
        full_prompt = f"{system}\n\nUser: {prompt}\n\nBibTeX:\n"
        log.debug("Prompt:\n%s", full_prompt)

        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()

        with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
            output = self._syn.infer(full_prompt)

        logs = stdout_buffer.getvalue() + "\n" + stderr_buffer.getvalue()
        fallback = syn_fallback_seen(logs)

        if isinstance(output, list):
            text = output[0] if output else ""
        else:
            text = str(output)

        return text.strip(), fallback

    # ------------------------------------------------------------------

    def generate_and_validate(self, prompt: str) -> dict:
        """
        Generate BibTeX and validate it with the Lark parser.
        """
        bibtex_text, fallback = self.generate(prompt)
        valid, error = validate_bibtex(self._validator, bibtex_text)

        return {
            "prompt": prompt,
            "output": bibtex_text,
            "valid": valid,
            "error": error,
            "fallback": fallback,
        }


# ---------------------------------------------------------------------------
# Pretty-printing
# ---------------------------------------------------------------------------

_SEP = "-" * 72


def print_result(label: str, result: dict, idx: int) -> None:
    print(f"\n{_SEP}")
    print(f"Prompt {idx}: {label}")
    print(_SEP)
    print(f"User: {result['prompt']}\n")
    print("Generated BibTeX:")
    print(textwrap.indent(result["output"], "    "))
    print()

    if result["valid"]:
        print("Grammar validation: PASSED")
    else:
        print(f"Grammar validation: FAILED {result['error']}")

    if result["fallback"]:
        print("SynCode fallback was detected.")
    else:
        print("No SynCode fallback detected.")


def print_summary(results: list[dict]) -> None:
    total = len(results)
    passed = sum(1 for r in results if r["valid"])
    fallback_count = sum(1 for r in results if r["fallback"])

    print(f"\n{_SEP}")
    print(f"Summary: {passed}/{total} outputs passed grammar validation")
    print(f"SynCode fallbacks: {fallback_count}/{total}")
    print(_SEP)



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate constrained BibTeX with SynCode.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"HuggingFace model ID (default: {DEFAULT_MODEL})",
    )
    p.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Torch device (default: cpu)",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=120,
        metavar="N",
        help="Maximum tokens per generation (default: 120)",
    )
    p.add_argument(
        "--grammar",
        type=Path,
        default=GRAMMAR_FILE,
        metavar="PATH",
        help=f"Path to bibtex.lark (default: {GRAMMAR_FILE})",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and validate the grammar, then exit without running the LLM.",
    )
    p.add_argument(
        "--validate",
        type=Path,
        metavar="FILE",
        help="Validate an existing .bib file against the grammar and exit.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )

    return p


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = build_arg_parser().parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    grammar = load_grammar(args.grammar)

    if args.dry_run:
        log.info("Building Lark LALR(1) parse tables")
        build_validator(grammar)
        log.info("Grammar is valid LALR(1).Exiting (--dry-run).")
        return

    if args.validate:
        validate_file(args.validate, grammar)
        return

    engine = BibTeXSynCode(
        model_name=args.model,
        grammar=grammar,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )

    results: list[dict] = []

    for idx, (label, prompt) in enumerate(PROMPTS, start=1):
        log.info("Running prompt %d/%d: %s", idx, len(PROMPTS), label)
        result = engine.generate_and_validate(prompt)
        results.append(result)
        print_result(label, result, idx)

    print_summary(results)


if __name__ == "__main__":
    main()