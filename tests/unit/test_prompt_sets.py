"""Unit tests for the typed prompt sets. No network calls. No DB spinup."""

import inspect
import re
import string
from dataclasses import fields, replace
from typing import TYPE_CHECKING

import pytest

from civica.assessment.prompts import QUIZ_PROMPTS
from civica.explanation.prompts import EXPLANATION_PROMPTS
from civica.graph.prompts import PLANNER_PROMPTS
from civica.graph.tool_names import PlannerTool
from civica.llm.style import WRITING_STYLE
from tests.support.prompts import prompt_text_hash

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

# Editing a prompt means bumping its set's version and re-pinning the hash here, together.
_PINS: list[tuple["DataclassInstance", str, str]] = [
    (QUIZ_PROMPTS, "quiz-v005", "49cfcdaafb74e7254e87175ace9bf427c9745c64cb6269a93f17861615eb2dbe"),
    (PLANNER_PROMPTS, "planner-v010", "03da61b0f621f45009211b88cf76ef403e89f4299c3b0a8313d3288d32cb87c5"),
    (EXPLANATION_PROMPTS, "explanation-v003", "770e8d52f994fa47ef23949ad3f6cff16b344f5c73135198eb0528f83a0bf00e"),
]
_PIN_IDS = ["quiz", "planner", "explanation"]

_TEXT_FIELDS = [
    (prompt_set, f.name)
    for prompt_set, *_ in _PINS
    for f in fields(prompt_set)
    if f.name != "version"
]

# Each `<name>_template` field is filled by the render method `<name>`.
_TEMPLATE_SUFFIX = "_template"
_TEMPLATE_FIELDS = [pair for pair in _TEXT_FIELDS if pair[1].endswith(_TEMPLATE_SUFFIX)]
_EXTRA_PLACEHOLDER = "sample_extra"

_SAMPLE_THEME = "sample-theme"
_SAMPLE_COUNT = 42
_SAMPLE_BODY = "sample-body"
_SAMPLE_QUESTION = "sample-question"

# Word limits and length rules pinned as literals, so a passing test proves the prompt text.
_LESSON_WORDS = 150
_BRIEF_WORDS = 80
_LENGTH_RULES = (
    "start with the key point",
    "at most three bullets",
    "no more than one heading",
    "no closing summary",
    "do not repeat facts",
)
_BRIEF_FOLLOW_UPS = ("explain that more simply", "another example")
_BRIEF_REQUESTS = ("short", "summary")
_NEGATION = re.compile(r"\b(not|never)\b")
_LESSON = "lesson"

# After a lesson or quiz the reply is one short sentence that restates none of what the learner sees.
_FINAL_MESSAGE = "final message"
_SHORT_REPLY = "one short sentence"
_NOT_RESTATED = ("lesson", "quiz question", "options", "check question")
# Turns where the model kept recapping in planner-v009: brief lessons and a lesson with its comprehension check.
_SHORT_REPLY_CASES = ("brief lesson", "one-question check")
# The general reply rule keeps French vocabulary, which invites a recap, so it applies only without a lesson or quiz.
_VOCABULARY_RULE = "key french vocabulary"
_NO_LESSON_OR_QUIZ = "no lesson or quiz"

# Off-topic requests get this exact reply, no content tools, and a pointer back to lessons and quizzes.
_OFF_TOPIC_REPLY = "Civica only covers the civics exam. It is not intended for general chat."
_NO_CONTENT_TOOLS = "no content tools"
_SUGGESTION = ("suggest", "lesson", "quiz")


def _planner_sentences() -> list[str]:
    return [sentence.lower() for sentence in PLANNER_PROMPTS.system().split(". ")]


def _brief_rules() -> list[str]:
    return [sentence for sentence in _planner_sentences() if "brief=true" in sentence]


class TestVersionPins:
    """A prompt text change without a version bump fails here."""

    @pytest.mark.parametrize(("prompt_set", "version", "text_hash"), _PINS, ids=_PIN_IDS)
    def test_version_and_text_are_pinned_together(
        self, prompt_set: "DataclassInstance", version: str, text_hash: str
    ) -> None:
        assert (getattr(prompt_set, "version"), prompt_text_hash(prompt_set)) == (version, text_hash)

    @pytest.mark.parametrize(("prompt_set", "field_name"), _TEXT_FIELDS)
    def test_every_prompt_field_moves_the_hash(
        self, prompt_set: "DataclassInstance", field_name: str
    ) -> None:
        edited = replace(prompt_set, **{field_name: getattr(prompt_set, field_name) + " edited"})  # type: ignore[type-var]

        assert prompt_text_hash(edited) != prompt_text_hash(prompt_set)

    def test_prompt_sets_are_frozen(self) -> None:
        with pytest.raises(AttributeError):
            QUIZ_PROMPTS.version = "sample-version"  # type: ignore[misc]


def _placeholder_mismatch(prompt_set: "DataclassInstance", field_name: str) -> set[str]:
    """Names used by the template but not accepted by its render method, or the reverse."""
    template: str = getattr(prompt_set, field_name)
    placeholders = {name for _, name, _, _ in string.Formatter().parse(template) if name is not None}
    render = getattr(prompt_set, field_name.removesuffix(_TEMPLATE_SUFFIX))
    return placeholders ^ set(inspect.signature(render).parameters)


class TestTemplatePlaceholders:
    """A template's placeholders match its render method's arguments exactly."""

    def test_every_prompt_set_has_a_template(self) -> None:
        assert {id(prompt_set) for prompt_set, _ in _TEMPLATE_FIELDS} == {
            id(prompt_set) for prompt_set, *_ in _PINS
        }

    @pytest.mark.parametrize(("prompt_set", "field_name"), _TEMPLATE_FIELDS)
    def test_placeholders_match_render_arguments(
        self, prompt_set: "DataclassInstance", field_name: str
    ) -> None:
        assert _placeholder_mismatch(prompt_set, field_name) == set()

    @pytest.mark.parametrize(("prompt_set", "field_name"), _TEMPLATE_FIELDS)
    def test_unknown_placeholder_is_caught(
        self, prompt_set: "DataclassInstance", field_name: str
    ) -> None:
        template = getattr(prompt_set, field_name) + "{" + _EXTRA_PLACEHOLDER + "}"
        edited = replace(prompt_set, **{field_name: template})  # type: ignore[type-var]

        assert _placeholder_mismatch(edited, field_name) == {_EXTRA_PLACEHOLDER}


class TestRenderMethods:
    """Templated prompts are filled through typed methods."""

    def test_quiz_human_carries_its_arguments(self) -> None:
        text = QUIZ_PROMPTS.human(theme=_SAMPLE_THEME, count=_SAMPLE_COUNT, groups=_SAMPLE_BODY)

        assert all(value in text for value in (_SAMPLE_THEME, str(_SAMPLE_COUNT), _SAMPLE_BODY))
        assert "{" not in text

    def test_quiz_critic_human_carries_its_arguments(self) -> None:
        text = QUIZ_PROMPTS.critic_human(theme=_SAMPLE_THEME, count=_SAMPLE_COUNT, items=_SAMPLE_BODY)

        assert all(value in text for value in (_SAMPLE_THEME, str(_SAMPLE_COUNT), _SAMPLE_BODY))
        assert "{" not in text

    def test_planner_system_is_fully_rendered(self) -> None:
        assert "{" not in PLANNER_PROMPTS.system()

    def test_planner_system_sets_quiz_sizes(self) -> None:
        # A quiz with no count asked for has three questions; the check after a lesson stays at one.
        assert "n=3" in PLANNER_PROMPTS.system()
        assert "n=1" in PLANNER_PROMPTS.system()

    def test_planner_system_skips_the_check_on_follow_ups(self) -> None:
        (check_rule,) = [s for s in PLANNER_PROMPTS.system().split(". ") if "comprehension check" in s]
        assert "follow-up" in check_rule

    def test_planner_system_sets_brief_for_follow_ups(self) -> None:
        brief_rules = _brief_rules()
        assert brief_rules, "the planner prompt never asks for brief=true"
        assert all(any(f in rule for rule in brief_rules) for f in _BRIEF_FOLLOW_UPS)

    def test_planner_system_sets_brief_for_short_lesson_requests(self) -> None:
        # A first-time request for a short explanation or summary still goes through teach.
        assert any(word in rule for rule in _brief_rules() for word in _BRIEF_REQUESTS), (
            "no brief=true rule covers a request for a short explanation or summary"
        )

    def test_planner_system_rules_out_retrieve_corpus_for_lessons(self) -> None:
        corpus_rules = [
            s for s in _planner_sentences() if PlannerTool.RETRIEVE_CORPUS in s and _LESSON in s
        ]
        assert any(_NEGATION.search(rule) for rule in corpus_rules), (
            "no rule says retrieve_corpus is not a way to write a lesson"
        )

    def test_planner_system_keeps_the_final_message_short(self) -> None:
        final_rules = " ".join(s for s in _planner_sentences() if _FINAL_MESSAGE in s)
        assert _SHORT_REPLY in final_rules
        assert all(term in final_rules for term in _NOT_RESTATED)

    def test_planner_system_keeps_the_final_message_short_after_brief_lessons_and_checks(self) -> None:
        final_rules = " ".join(s for s in _planner_sentences() if _FINAL_MESSAGE in s)
        assert all(case in final_rules for case in _SHORT_REPLY_CASES)

    def test_planner_system_limits_the_vocabulary_reply_to_turns_without_a_lesson_or_quiz(self) -> None:
        vocabulary_rules = [s for s in _planner_sentences() if _VOCABULARY_RULE in s]
        assert vocabulary_rules, "the planner prompt has no rule about key French vocabulary"
        assert all(_NO_LESSON_OR_QUIZ in rule for rule in vocabulary_rules)

    def test_planner_system_carries_the_off_topic_reply(self) -> None:
        assert _OFF_TOPIC_REPLY in PLANNER_PROMPTS.system()

    def test_planner_system_steers_off_topic_requests_to_lessons_and_quizzes(self) -> None:
        system = PLANNER_PROMPTS.system()
        assert _OFF_TOPIC_REPLY in system, "the planner prompt has no off-topic reply"
        before, after = system.split(_OFF_TOPIC_REPLY, 1)
        # The rule is the sentence that introduces the reply plus the sentence that follows it.
        rule = (before.split(". ")[-1] + " " + after.split(". ")[0]).lower()
        assert _NO_CONTENT_TOOLS in rule
        assert all(term in rule for term in _SUGGESTION)

    def test_english_coach_prompts_carry_the_shared_writing_style(self) -> None:
        assert WRITING_STYLE in PLANNER_PROMPTS.system()
        assert WRITING_STYLE in EXPLANATION_PROMPTS.system(word_limit=_LESSON_WORDS)

    def test_explanation_system_is_fully_rendered(self) -> None:
        assert "{" not in EXPLANATION_PROMPTS.system(word_limit=_LESSON_WORDS)

    @pytest.mark.parametrize("word_limit", [_LESSON_WORDS, _BRIEF_WORDS])
    def test_explanation_system_sets_the_word_limit(self, word_limit: int) -> None:
        assert f"at most {word_limit} words" in EXPLANATION_PROMPTS.system(word_limit=word_limit)

    @pytest.mark.parametrize("rule", _LENGTH_RULES)
    def test_explanation_system_keeps_lessons_tight(self, rule: str) -> None:
        assert rule in EXPLANATION_PROMPTS.system(word_limit=_LESSON_WORDS).lower()

    def test_explanation_human_carries_its_arguments(self) -> None:
        text = EXPLANATION_PROMPTS.human(question=_SAMPLE_QUESTION, passages=_SAMPLE_BODY)

        assert _SAMPLE_QUESTION in text and _SAMPLE_BODY in text
        assert "{" not in text
