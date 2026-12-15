"""Evaluation harness for the document assistant (SPEC section 9.2).

Run with ``uv run python -m eval.run --help``. The modules:

- ``eval.data``    – loads FinanceBench questions (JSONL) and the extra "not found" questions (YAML)
- ``eval.metrics`` – retrieval hit matching and the summary aggregation (pure functions)
- ``eval.judge``   – LLM judge (fast Claude model, structured output) and its prompts
- ``eval.run``     – runs the questions through the real graph and writes the report
"""
