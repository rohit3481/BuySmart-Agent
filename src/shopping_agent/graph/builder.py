
from functools import wraps
from time import perf_counter

from langgraph.graph import StateGraph, END

from src.shopping_agent.graph.state import ShoppingState

from src.shopping_agent.nodes.classify_message_type import (
    classify_message_type_node,
)

from src.shopping_agent.nodes.classify_intent import (
    classify_intent_node,
)

from src.shopping_agent.nodes.answer_followup import (
    answer_followup_node,
)

from src.shopping_agent.nodes.parse_query import (
    parse_query_node,
)

from src.shopping_agent.nodes.search_products import (
    search_products_node,
)

from src.shopping_agent.nodes.validate_deals import (
    validate_deals_node,
)

from src.shopping_agent.nodes.rewrite_query import (
    rewrite_query_node,
)

from src.shopping_agent.nodes.price_validity import (
    price_validity_node,
)

from src.shopping_agent.nodes.synthesize import (
    synthesize_node,
)

from src.shopping_agent.graph.edges import (
    route_after_parse,
    route_after_intent,
    route_after_message_type,
    route_after_validation,
)

from src.shopping_agent.utils.logger import agent_logger

from src.shopping_agent.utils.usage_tracker import (
    record_node_latency,
)


# ==================================================
# CENTRALIZED NODE LATENCY TRACKING
# ==================================================

def timed_node(node_name, node_function):

    @wraps(node_function)
    def wrapper(state: ShoppingState) -> ShoppingState:

        started_at = perf_counter()

        try:

            return node_function(state)

        finally:

            elapsed = perf_counter() - started_at

            record_node_latency(
                node_name,
                elapsed
            )

            agent_logger.info(
                "Node latency: %s | %.3f seconds",
                node_name,
                elapsed,
            )

    return wrapper


# ==================================================
# INITIALIZE NEW SEARCH
# ==================================================

def initialize_search_node(
    state: ShoppingState
) -> ShoppingState:

    """Reset adaptive search information."""

    state["search_retry_count"] = 0
    state["attempted_search_queries"] = []
    state["raw_products"] = []
    state["validated_deals"] = []
    state["structured_recommendation"] = None
    state["serpapi_error_message"] = None

    return state


# ==================================================
# BUILD LANGGRAPH WORKFLOW
# ==================================================

def build_graph():

    agent_logger.info(
        "Compiling BuySmart Agent LangGraph workflow."
    )

    builder = StateGraph(ShoppingState)

    # Register all workflow nodes with timing wrappers.

    nodes = {
        "classify_message_type": classify_message_type_node,
        "classify_intent": classify_intent_node,
        "answer_followup": answer_followup_node,
        "parse_query": parse_query_node,
        "initialize_search": initialize_search_node,
        "search_products": search_products_node,
        "validate_deals": validate_deals_node,
        "rewrite_query": rewrite_query_node,
        "price_validity": price_validity_node,
        "synthesize": synthesize_node,
    }

    for node_name, node_function in nodes.items():

        builder.add_node(
            node_name,
            timed_node(
                node_name,
                node_function
            ),
        )

    # Entry point.

    builder.set_entry_point(
        "classify_message_type"
    )

    # Casual conversation or shopping request.

    builder.add_conditional_edges(
        "classify_message_type",
        route_after_message_type,
        {
            "end_chitchat": END,
            "classify_intent": "classify_intent",
        },
    )

    # New search or follow-up.

    builder.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "answer_followup": "answer_followup",
            "parse_query": "parse_query",
        },
    )

    builder.add_edge(
        "answer_followup",
        END,
    )

    # Clarification or product search.

    builder.add_conditional_edges(
        "parse_query",
        route_after_parse,
        {
            "end_clarification": END,
            "search_products": "initialize_search",
        },
    )

    builder.add_edge(
        "initialize_search",
        "search_products",
    )

    builder.add_edge(
        "search_products",
        "validate_deals",
    )

    # Adaptive search decision.

    builder.add_conditional_edges(
        "validate_deals",
        route_after_validation,
        {
            "rewrite_query": "rewrite_query",
            "price_validity": "price_validity",
        },
    )

    # Iterative feedback loop.

    builder.add_edge(
        "rewrite_query",
        "search_products",
    )

    # Final recommendation pipeline.

    builder.add_edge(
        "price_validity",
        "synthesize",
    )

    builder.add_edge(
        "synthesize",
        END,
    )

    agent_logger.info(
        "Latency tracking enabled for %d workflow nodes.",
        len(nodes),
    )

    return builder.compile()
