#!/usr/bin/env python3
"""
benchmark.py
------------
Benchmark comparing constrained BibTeX generation with SynCode against
unconstrained HuggingFace generation using the same model.

Metrics per prompt:
    1. grammatical_validity      — passes the Lark parser (0/1)
    2. structural_completeness   — contains @type, key, and balanced entry braces (0/1)
    3. field_completeness        — requested fields present, e.g. 3/5
    4. fallback                  — SynCode fell back to unconstrained decoding (0/1)

Prompt set:
    4 prompt classes × 2 prompts = 8 prompts

Usage:
    python benchmark.py --mode constrained --model HuggingFaceTB/SmolLM2-360M-Instruct --device cpu --max-new-tokens 120

    python benchmark.py --mode both --model HuggingFaceTB/SmolLM2-360M-Instruct --device cpu --max-new-tokens 120
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from lark import Lark, exceptions as lark_exc


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Paths / defaults
# ---------------------------------------------------------------------------

GRAMMAR_FILE = Path(__file__).parent / "bibtex.lark"
RESULTS_FILE = Path(__file__).parent / "results" / "benchmark_results.csv"
DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"

SYSTEM_PROMPT = (
    "You are a BibTeX citation generator. "
    "Output ONLY a single raw BibTeX entry. "
    "Do not include prose, markdown fences, notes, or explanations. "
    "Start immediately with '@'."
)


# ---------------------------------------------------------------------------
# Prompt representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PromptCase:
    prompt_id: str
    prompt_class: str
    prompt: str
    expected_type: str
    expected_key: str
    required_fields: tuple[str, ...]


# ---------------------------------------------------------------------------
# PROMPTS: 4 classes × 2 prompts = 8 prompts
# ---------------------------------------------------------------------------

PROMPTS: dict[str, list[PromptCase]] = {
    "vague": [
        PromptCase(
            prompt_id="vague_llm_security",
            prompt_class="vague",
            prompt="Generate a BibTeX entry for a recent paper on LLM security.",
            expected_type="article",
            expected_key="",
            required_fields=("author", "title", "year"),
        ),
        PromptCase(
            prompt_id="vague_rl_book",
            prompt_class="vague",
            prompt="Give me a BibTeX entry for a reinforcement learning book.",
            expected_type="book",
            expected_key="",
            required_fields=("author", "title", "publisher", "year"),
        ),
    ],
    "task_specific": [
        PromptCase(
            prompt_id="task_article_llm_security",
            prompt_class="task_specific",
            prompt=(
                "Create a BibTeX @article entry for a paper about LLM security, "
                "prompt injection, and jailbreaking."
            ),
            expected_type="article",
            expected_key="",
            required_fields=("author", "title", "journal", "year"),
        ),
        PromptCase(
            prompt_id="task_conference_transformers",
            prompt_class="task_specific",
            prompt=(
                "Create a BibTeX citation for a conference paper about efficient "
                "transformer architectures at NeurIPS 2023."
            ),
            expected_type="inproceedings",
            expected_key="",
            required_fields=("author", "title", "booktitle", "year"),
        ),
    ],
    "constrained_instruction": [
        PromptCase(
            prompt_id="constrained_article_llm_security",
            prompt_class="constrained_instruction",
            prompt=(
                "Return exactly one complete BibTeX @article entry and nothing else. "
                "Use the citation key LLMSecurity2023. "
                "Include the fields author, title, journal, year, pages, and doi."
            ),
            expected_type="article",
            expected_key="LLMSecurity2023",
            required_fields=("author", "title", "journal", "year", "pages", "doi"),
        ),
        PromptCase(
            prompt_id="constrained_book_sutton_barto",
            prompt_class="constrained_instruction",
            prompt=(
                "Return exactly one complete BibTeX @book entry and nothing else. "
                "Use the citation key SuttonBarto2018. "
                "Include the fields author, title, publisher, year, and edition."
            ),
            expected_type="book",
            expected_key="SuttonBarto2018",
            required_fields=("author", "title", "publisher", "year", "edition"),
        ),
    ],
    "template_guided": [
        PromptCase(
            prompt_id="template_article_llm_security",
            prompt_class="template_guided",
            prompt=(
                "Return only BibTeX using this structure:\n"
                "@article{LLMSecurity2023,\n"
                "  author = {...},\n"
                "  title = {...},\n"
                "  journal = {...},\n"
                "  year = {...},\n"
                "  pages = {...},\n"
                "  doi = {...}\n"
                "}"
            ),
            expected_type="article",
            expected_key="LLMSecurity2023",
            required_fields=("author", "title", "journal", "year", "pages", "doi"),
        ),
        PromptCase(
            prompt_id="template_inproceedings_smith_johnson",
            prompt_class="template_guided",
            prompt=(
                "Return only BibTeX using this structure:\n"
                "@inproceedings{SmithJohnson2023,\n"
                "  author = {...},\n"
                "  title = {...},\n"
                "  booktitle = {...},\n"
                "  year = {...},\n"
                "  pages = {...}\n"
                "}"
            ),
            expected_type="inproceedings",
            expected_key="SmithJohnson2023",
            required_fields=("author", "title", "booktitle", "year", "pages"),
        ),
    ],
}


# ---------------------------------------------------------------------------
# Grammar validator
# ---------------------------------------------------------------------------

def load_grammar(path: Path = GRAMMAR_FILE) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Cannot find grammar file: {path}")
    return path.read_text(encoding="utf-8")


def build_validator(grammar: str) -> Lark:
    # Validate complete outputs as full BibTeX files.
    # SynCode itself uses the default grammar start, i.e. one_item.
    return Lark(grammar, start="bibtex", parser="lalr")


def validate_bibtex(parser: Lark, text: str) -> tuple[bool, str]:
    cleaned = text.strip()

    if not cleaned:
        return False, "empty output"

    if "@" not in cleaned:
        return False, "missing @ entry"

    try:
        parser.parse(cleaned)
        return True, ""
    except lark_exc.UnexpectedToken as exc:
        return False, f"Unexpected token {exc.token!r} at line {exc.line}, col {exc.column}"
    except lark_exc.UnexpectedCharacters as exc:
        return False, f"Unexpected character {exc.char!r} at line {exc.line}, col {exc.column}"
    except lark_exc.ParseError as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# Output parsing for metrics
# ---------------------------------------------------------------------------

ENTRY_RE = re.compile(
    r"@(?P<type>[A-Za-z]+)\s*[\{\(]\s*(?P<key>[^,\s{}\(\)=]+)",
    re.MULTILINE,
)

FIELD_RE = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_:\-]*)\s*=",
    re.MULTILINE,
)


def extract_entry_header(output: str) -> tuple[str, str]:
    """
    Return (entry_type, citation_key) from the first BibTeX-looking entry.
    Empty strings mean not found.
    """
    match = ENTRY_RE.search(output)
    if not match:
        return "", ""
    return match.group("type"), match.group("key")


def braces_balanced_for_first_entry(output: str) -> bool:
    """
    Approximate structural check: from the first @, braces or parentheses must
    return to depth zero at least once.
    """
    start = output.find("@")
    if start == -1:
        return False

    brace_pos = output.find("{", start)
    paren_pos = output.find("(", start)

    if brace_pos == -1 and paren_pos == -1:
        return False

    if brace_pos != -1 and (paren_pos == -1 or brace_pos < paren_pos):
        open_pos = brace_pos
        open_ch, close_ch = "{", "}"
    else:
        open_pos = paren_pos
        open_ch, close_ch = "(", ")"

    depth = 0
    in_quote = False
    escaped = False

    for i in range(open_pos, len(output)):
        ch = output[i]

        if escaped:
            escaped = False
            continue

        if ch == "\\":
            escaped = True
            continue

        if ch == '"':
            in_quote = not in_quote
            continue

        if in_quote:
            continue

        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return True

    return False


def get_present_fields(output: str) -> set[str]:
    return {m.group("name").lower() for m in FIELD_RE.finditer(output)}


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

def make_full_prompt(prompt: str) -> str:
    return f"{SYSTEM_PROMPT}\n\nUser: {prompt}\n\nBibTeX:\n"


# ---------------------------------------------------------------------------
# Fallback detection
# ---------------------------------------------------------------------------

class _FallbackDetector(logging.Handler):
    TRIGGERS = (
        "Falling back to unconstrained decoding",
        "Parsing failed!",
    )

    def __init__(self) -> None:
        super().__init__()
        self.detected = False

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if any(trigger in message for trigger in self.TRIGGERS):
            self.detected = True


# ---------------------------------------------------------------------------
# run_constrained(): SynCode + grammar
# ---------------------------------------------------------------------------

def run_constrained(syncode_engine, prompt: str) -> tuple[str, bool, float]:
    """
    Run SynCode constrained generation.

    Returns:
        output, fallback_detected, elapsed_seconds
    """
    full_prompt = make_full_prompt(prompt)

    detector = _FallbackDetector()
    root_logger = logging.getLogger()
    root_logger.addHandler(detector)

    start = time.perf_counter()
    try:
        output = syncode_engine.infer(full_prompt)
    finally:
        elapsed = time.perf_counter() - start
        root_logger.removeHandler(detector)

    if isinstance(output, list):
        text = output[0] if output else ""
    else:
        text = str(output)

    return text.strip(), detector.detected, elapsed


# ---------------------------------------------------------------------------
# run_unconstrained(): plain HuggingFace generation
# ---------------------------------------------------------------------------

def run_unconstrained(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, float]:
    """
    Run plain HuggingFace generation with the same model, no SynCode mask.
    """
    import torch

    full_prompt = make_full_prompt(prompt)

    start = time.perf_counter()

    inputs = tokenizer(full_prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    elapsed = time.perf_counter() - start

    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = generated[0][prompt_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return text.strip(), elapsed


# ---------------------------------------------------------------------------
# score_result(): requested metrics
# ---------------------------------------------------------------------------

def score_result(parser: Lark, output: str, case: PromptCase, fallback: bool = False) -> dict[str, object]:
    """
    Compute requested metrics:
        1. grammatical_validity
        2. structural_completeness
        3. field_completeness
        4. fallback
    """
    grammatical_validity, parse_error = validate_bibtex(parser, output)

    entry_type, citation_key = extract_entry_header(output)
    has_type = bool(entry_type)
    has_key = bool(citation_key)
    has_balanced_entry = braces_balanced_for_first_entry(output)

    structural_completeness = int(has_type and has_key and has_balanced_entry)

    expected_type_match = (
        entry_type.lower() == case.expected_type.lower()
        if case.expected_type
        else bool(entry_type)
    )

    expected_key_match = (
        citation_key == case.expected_key
        if case.expected_key
        else bool(citation_key)
    )

    present_fields = get_present_fields(output)
    required_fields = tuple(field.lower() for field in case.required_fields)
    matched_fields = tuple(field for field in required_fields if field in present_fields)

    required_count = len(required_fields)
    matched_count = len(matched_fields)
    field_ratio = matched_count / required_count if required_count else 1.0

    return {
        "grammatical_validity": int(grammatical_validity),
        "structural_completeness": structural_completeness,
        "field_completeness": f"{matched_count}/{required_count}",
        "field_completeness_ratio": round(field_ratio, 4),
        "fallback": int(fallback),
        "entry_type": entry_type,
        "citation_key": citation_key,
        "expected_type": case.expected_type,
        "expected_key": case.expected_key,
        "expected_type_match": int(expected_type_match),
        "expected_key_match": int(expected_key_match),
        "required_fields": ",".join(required_fields),
        "present_fields": ",".join(sorted(present_fields)),
        "matched_fields": ",".join(matched_fields),
        "parse_error": parse_error,
    }


# ---------------------------------------------------------------------------
# print_table(): table for presentation
# ---------------------------------------------------------------------------

def print_table(rows: list[dict[str, object]]) -> None:
    headers = [
        "mode",
        "class",
        "prompt_id",
        "grammar",
        "struct",
        "fields",
        "fallback",
    ]

    table_rows = []
    for row in rows:
        table_rows.append([
            str(row["mode"]),
            str(row["prompt_class"]),
            str(row["prompt_id"]),
            str(row["grammatical_validity"]),
            str(row["structural_completeness"]),
            str(row["field_completeness"]),
            str(row["fallback"]),
        ])

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in table_rows))
        for i in range(len(headers))
    ]

    line = " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers)))
    sep = "-+-".join("-" * w for w in widths)

    print("\n" + line)
    print(sep)
    for r in table_rows:
        print(" | ".join(r[i].ljust(widths[i]) for i in range(len(headers))))


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "mode",
    "prompt_class",
    "prompt_id",
    "prompt",
    "output",
    "grammatical_validity",
    "structural_completeness",
    "field_completeness",
    "field_completeness_ratio",
    "fallback",
    "entry_type",
    "citation_key",
    "expected_type",
    "expected_key",
    "expected_type_match",
    "expected_key_match",
    "required_fields",
    "present_fields",
    "matched_fields",
    "parse_error",
    "time_seconds",
]


def save_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})


# ---------------------------------------------------------------------------
# Model initialization
# ---------------------------------------------------------------------------

def init_syncode(model_name: str, grammar: str, device: str, max_new_tokens: int):
    from syncode import Syncode

    return Syncode(
        model=model_name,
        grammar=grammar,
        parse_output_only=True,
        mode="grammar_strict",
        device=device,
        max_new_tokens=max_new_tokens,
    )


def init_hf_model(model_name: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto" if device == "cpu" else None,
    )

    if device != "cpu":
        model = model.to(device)

    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Constrained vs unconstrained BibTeX benchmark.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--grammar", type=Path, default=GRAMMAR_FILE)
    p.add_argument("--csv", type=Path, default=RESULTS_FILE)
    p.add_argument(
        "--mode",
        choices=["both", "constrained", "unconstrained"],
        default="both",
        help="Which generation mode to run.",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    grammar = load_grammar(args.grammar)
    parser = build_validator(grammar)

    rows: list[dict[str, object]] = []

    syncode_engine = None
    hf_model = None
    hf_tokenizer = None

    if args.mode in {"both", "constrained"}:
        log.info("Initialising SynCode constrained engine...")
        syncode_engine = init_syncode(
            model_name=args.model,
            grammar=grammar,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )

    if args.mode in {"both", "unconstrained"}:
        log.info("Initialising plain HuggingFace model...")
        hf_model, hf_tokenizer = init_hf_model(args.model, args.device)

    for prompt_class, cases in PROMPTS.items():
        for case in cases:
            if syncode_engine is not None:
                log.info("Constrained: %s / %s", prompt_class, case.prompt_id)
                output, fallback, elapsed = run_constrained(syncode_engine, case.prompt)
                metrics = score_result(parser, output, case, fallback=fallback)
                rows.append({
                    "mode": "constrained",
                    "prompt_class": prompt_class,
                    "prompt_id": case.prompt_id,
                    "prompt": case.prompt,
                    "output": output,
                    "time_seconds": round(elapsed, 4),
                    **metrics,
                })

            if hf_model is not None and hf_tokenizer is not None:
                log.info("Unconstrained: %s / %s", prompt_class, case.prompt_id)
                output, elapsed = run_unconstrained(
                    model=hf_model,
                    tokenizer=hf_tokenizer,
                    prompt=case.prompt,
                    max_new_tokens=args.max_new_tokens,
                )
                metrics = score_result(parser, output, case, fallback=False)
                rows.append({
                    "mode": "unconstrained",
                    "prompt_class": prompt_class,
                    "prompt_id": case.prompt_id,
                    "prompt": case.prompt,
                    "output": output,
                    "time_seconds": round(elapsed, 4),
                    **metrics,
                })

    print_table(rows)
    save_csv(rows, args.csv)
    print(f"\nSaved benchmark CSV to: {args.csv}")


if __name__ == "__main__":
    main()