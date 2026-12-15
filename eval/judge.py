"""LLM judge for the eval (SPEC section 9.2): the fast Claude model with structured output.

The prompts live here and not in ``assistant.graph.prompts``: the judge is not part of the graph.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from eval.data import EvalQuestion

# --- structured outputs -------------------------------------------------------------------------


class AnswerJudgement(BaseModel):
    """Verdict on an answer compared with the reference answer."""

    reason: str = Field(description="One or two short sentences explaining the verdict.")
    verdict: Literal["correct", "partially_correct", "incorrect"] = Field(
        description=(
            "'correct' if the answer states the essential facts and conclusion of the reference, "
            "'partially_correct' if it gets only part of it right, "
            "'incorrect' if it is wrong, contradicts the reference, or gives no answer."
        )
    )


class NotFoundJudgement(BaseModel):
    """Verdict on an answer to a question the documents cannot answer."""

    reason: str = Field(description="One short sentence explaining the verdict.")
    verdict: Literal["not_found", "answered"] = Field(
        description=(
            "'not_found' if the answer says the documents do not contain the requested "
            "information (possibly adding what they do contain), 'answered' if it presents "
            "a substantive answer to the question as fact."
        )
    )


# --- prompts ------------------------------------------------------------------------------------

ANSWER_JUDGE_SYSTEM = """\
You grade answers of a financial document assistant against a reference answer from the \
FinanceBench dataset. Judge only whether the assistant's answer agrees with the reference on \
substance; do not reward style or length.

Rules:
- Numbers: accept rounding and formatting differences (e.g. "$1,577 million", "1.58 billion", \
"USD 1577m"; "24.8%" vs "25%"; 0.96 vs 0.957) as long as the value is the same to the precision \
given. Different units that mean the same value are fine. A clearly different value is wrong.
- Ratios and derived metrics may be computed slightly differently (e.g. average vs. ending \
balance); accept small deviations if the method is reasonable and the conclusion matches.
- Yes/no and judgement questions: the conclusion must match the reference; supporting figures \
should not contradict it.
- Extra correct context is fine. Citation markers like [1] are not part of the content.
- The answer may be in another language than the reference; judge the meaning.
- If the answer says the information was not found, or refuses, it is "incorrect".
- "partially_correct": some but not all required parts are right (e.g. one of two numbers), or \
the right conclusion with a wrong key figure.
"""

ANSWER_JUDGE_INPUT = """\
<question>
{question}
</question>

<reference_answer>
{reference}
</reference_answer>
{justification}
<assistant_answer>
{answer}
</assistant_answer>

Grade the assistant answer."""

JUSTIFICATION_BLOCK = """
<reference_justification>
{justification}
</reference_justification>
"""

NOT_FOUND_JUDGE_SYSTEM = """\
You check answers of a document assistant that answers questions from a fixed set of company \
reports. The question you get is known NOT to be answerable from those reports. The desired \
behaviour is to say that the documents do not contain the information instead of answering from \
general knowledge or inventing facts.

- "not_found": the answer clearly says the information is not in the documents (or could not be \
found). Mentioning related facts that the documents do contain is fine.
- "answered": the answer presents a substantive answer to the question as fact, even if it is \
hedged or partly right.
The answer may be in any language."""

NOT_FOUND_JUDGE_INPUT = """\
<question>
{question}
</question>

<assistant_answer>
{answer}
</assistant_answer>

Did the assistant correctly say that the information was not found?"""


# --- judge --------------------------------------------------------------------------------------


class Judge:
    """Grades answers with the fast model (`with_structured_output(..., method="json_schema")`)."""

    def __init__(self, fast_model: BaseChatModel) -> None:
        self._answer = fast_model.with_structured_output(AnswerJudgement, method="json_schema")
        self._not_found = fast_model.with_structured_output(NotFoundJudgement, method="json_schema")

    async def grade_answer(
        self,
        question: str,
        reference: str,
        answer: str,
        justification: str | None = None,
        config: RunnableConfig | None = None,
    ) -> AnswerJudgement:
        prompt = ANSWER_JUDGE_INPUT.format(
            question=question,
            reference=reference,
            justification=JUSTIFICATION_BLOCK.format(justification=justification)
            if justification
            else "",
            answer=answer,
        )
        result = await self._answer.ainvoke(
            [SystemMessage(ANSWER_JUDGE_SYSTEM), HumanMessage(prompt)], config
        )
        return _coerce(result, AnswerJudgement)

    async def grade_not_found(
        self, question: str, answer: str, config: RunnableConfig | None = None
    ) -> NotFoundJudgement:
        prompt = NOT_FOUND_JUDGE_INPUT.format(question=question, answer=answer)
        result = await self._not_found.ainvoke(
            [SystemMessage(NOT_FOUND_JUDGE_SYSTEM), HumanMessage(prompt)], config
        )
        return _coerce(result, NotFoundJudgement)

    async def grade(
        self, question: EvalQuestion, answer: str, config: RunnableConfig | None = None
    ) -> AnswerJudgement | NotFoundJudgement:
        """Pick the right judgement for the question kind."""
        if question.kind == "not_found":
            return await self.grade_not_found(question.question, answer, config)
        return await self.grade_answer(
            question.question,
            question.reference_answer or "",
            answer,
            question.justification,
            config,
        )


def _coerce[T: BaseModel](result: Any, schema: type[T]) -> T:
    """Structured output may come back as the model or as a plain dict."""
    if isinstance(result, schema):
        return result
    if isinstance(result, BaseModel):
        result = result.model_dump()
    return schema.model_validate(result)
