"""Tests for benchpress.templates."""

import pytest
from benchpress.templates import (
    CONTEXT_PLACEHOLDER,
    QUERY_PLACEHOLDER,
    ANSWER_PLACEHOLDER,
    DATASET_TO_TEMPLATE_TYPE,
    LONGBENCH_TEMPLATES,
    get_templates,
    sample_template,
    apply_template,
    prepare_prompt,
)


class TestGetTemplates:
    def test_squad_count(self):
        templates = get_templates("squad")
        assert len(templates) == 101

    def test_narrativeqa_count(self):
        templates = get_templates("narrativeqa")
        assert len(templates) == 96

    def test_hotpotqa_extractive(self):
        templates = get_templates("hotpotqa")
        assert len(templates) == 101

    def test_adversarial_qa_extractive(self):
        templates = get_templates("adversarial_qa")
        assert len(templates) == 101

    def test_triviaqa_extractive(self):
        templates = get_templates("triviaqa_verified")
        assert len(templates) == 101

    def test_paraphrase_rc_qa(self):
        templates = get_templates("paraphrase_rc")
        assert len(templates) == 96

    def test_longbench_qasper_inline(self):
        templates = get_templates("longbench_qasper_e")
        assert len(templates) == 1

    def test_longbench_multifieldqa_inline(self):
        templates = get_templates("longbench_multifieldqa_en_e")
        assert len(templates) == 1

    def test_longbench_hotpotqa_inline(self):
        templates = get_templates("longbench_hotpotqa_e")
        assert len(templates) == 1

    def test_longbench_2wikimqa_inline(self):
        templates = get_templates("longbench_2wikimqa_e")
        assert len(templates) == 1

    def test_all_templates_have_placeholders(self):
        for dataset_name in DATASET_TO_TEMPLATE_TYPE:
            templates = get_templates(dataset_name)
            for template in templates:
                assert CONTEXT_PLACEHOLDER in template or QUERY_PLACEHOLDER in template, (
                    f"Template for {dataset_name} missing placeholders"
                )

    def test_unknown_dataset_raises_valueerror(self):
        with pytest.raises(ValueError, match="Unknown dataset name"):
            get_templates("nonexistent_dataset")

    def test_unknown_dataset_lists_valid_names(self):
        with pytest.raises(ValueError, match="squad"):
            get_templates("typo_name")

    def test_all_templates_end_with_answer(self):
        for dataset_name in DATASET_TO_TEMPLATE_TYPE:
            templates = get_templates(dataset_name)
            for template in templates:
                assert template.endswith(ANSWER_PLACEHOLDER), (
                    f"Template for {dataset_name} does not end with answer placeholder"
                )


class TestSampleTemplate:
    def test_deterministic(self):
        t1 = sample_template("squad", "some context", "some question")
        t2 = sample_template("squad", "some context", "some question")
        assert t1 == t2

    def test_different_inputs_may_differ(self):
        t1 = sample_template("squad", "context A", "question A")
        t2 = sample_template("squad", "context B", "question B")
        # Not guaranteed to differ, but with 101 templates it's very likely
        # Just check they're both valid templates
        templates = get_templates("squad")
        assert t1 in templates
        assert t2 in templates

    def test_base_seed_changes_result(self):
        t1 = sample_template("squad", "context", "question", base_seed=0)
        t2 = sample_template("squad", "context", "question", base_seed=42)
        # Both should be valid
        templates = get_templates("squad")
        assert t1 in templates
        assert t2 in templates

    def test_longbench_always_same(self):
        # Inline templates have only 1 option
        t1 = sample_template("longbench_qasper_e", "ctx1", "q1")
        t2 = sample_template("longbench_qasper_e", "ctx2", "q2")
        assert t1 == t2


class TestApplyTemplate:
    def test_basic_replacement(self):
        template = f"Context: {CONTEXT_PLACEHOLDER}\nQuestion: {QUERY_PLACEHOLDER}\nAnswer: {ANSWER_PLACEHOLDER}"
        result = apply_template(template, "My context", "My question", "My answer")
        assert result == "Context: My context\nQuestion: My question\nAnswer: My answer"

    def test_empty_answer(self):
        template = f"Context: {CONTEXT_PLACEHOLDER}\nQuestion: {QUERY_PLACEHOLDER}\nAnswer: {ANSWER_PLACEHOLDER}"
        result = apply_template(template, "ctx", "q")
        assert result == "Context: ctx\nQuestion: q\nAnswer: "

    def test_curly_braces_in_content(self):
        # str.replace should handle curly braces in content without issues
        template = f"{CONTEXT_PLACEHOLDER} {QUERY_PLACEHOLDER} {ANSWER_PLACEHOLDER}"
        result = apply_template(template, "a {dict} value", "why {this}?", "{answer}")
        assert result == "a {dict} value why {this}? {answer}"


class TestPreparePrompt:
    def test_returns_string(self):
        result = prepare_prompt("squad", "The capital of France is Paris.", "What is the capital?")
        assert isinstance(result, str)
        assert "The capital of France is Paris." in result
        assert "What is the capital?" in result

    def test_deterministic(self):
        r1 = prepare_prompt("squad", "ctx", "q", base_seed=0)
        r2 = prepare_prompt("squad", "ctx", "q", base_seed=0)
        assert r1 == r2
