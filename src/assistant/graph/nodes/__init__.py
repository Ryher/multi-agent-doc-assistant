"""Node factories of the agent graph. Each takes its dependencies and returns an async node."""

from assistant.graph.nodes.answer import make_answer_node
from assistant.graph.nodes.grader import make_grader_node
from assistant.graph.nodes.research import make_research_node
from assistant.graph.nodes.router import make_router_node

__all__ = ["make_answer_node", "make_grader_node", "make_research_node", "make_router_node"]
