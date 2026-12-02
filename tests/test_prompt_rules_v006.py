"""Tests for the rules of grounded_answer_v006, from the faults of a bank run against the pod.

Each rule answers a reply the grounding validator let through because its
numbers were in a record: one flagged campaign named as the only one, a value
credited to a source its block does not name, an interpretation of a score, a
comparison across records, and a calculation.
"""

from __future__ import annotations

from pathlib import Path

from project5_ai.llm.prompts import DEFAULT_PROMPT_VERSION, load_prompt_template

PROMPT_CONFIG_PATH = Path("config/prompts.yaml")


def system_text() -> str:
    return load_prompt_template(PROMPT_CONFIG_PATH).system_template


def test_the_prompt_version_is_v006() -> None:
    assert DEFAULT_PROMPT_VERSION == "grounded_answer_v006"
    assert load_prompt_template(PROMPT_CONFIG_PATH).version == "grounded_answer_v006"


def test_every_block_that_answers_a_which_question_is_named() -> None:
    assert (
        "When the question asks which ones, name every block that answers it, "
        "and do not write that there are no others."
    ) in system_text()


def test_a_value_is_not_explained_or_credited_to_an_unnamed_source() -> None:
    system = system_text()

    assert "Do not explain what a value means, what it indicates or why it is so." in system
    assert (
        "Do not say a value comes from a source, a person or a system that its block does not name."
        in system
    )


def test_no_comparison_conclusion_or_calculation_across_blocks() -> None:
    system = system_text()

    assert (
        "Do not compare blocks, rank them or draw a conclusion across them "
        "unless one block states it." in system
    )
    assert "Do not calculate a value." in system


def test_the_earlier_rules_stay() -> None:
    system = system_text()

    assert "Answer only what the question asks. Do not add other facts from the blocks." in system
    assert "Do not use outside knowledge." in system
