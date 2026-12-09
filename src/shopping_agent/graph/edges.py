
from src.shopping_agent.graph.state import ShoppingState
from src.shopping_agent.utils.logger import agent_logger


MAX_SEARCH_RETRIES = 2
MIN_VALID_PRODUCTS = 2


def route_after_parse(state: ShoppingState) -> str:

    if state.get("clarification_needed"):
        agent_logger.info(
            "Clarification needed. Routing -> END"
        )
        return "end_clarification"

    return "search_products"


def route_after_intent(state: ShoppingState) -> str:

    if state.get("intent") == "FOLLOW_UP":
        agent_logger.info(
            "Routing -> answer_followup"
        )
        return "answer_followup"

    return "parse_query"


def route_after_message_type(state: ShoppingState) -> str:

    if state.get("message_type") == "CHITCHAT":
        return "end_chitchat"

    return "classify_intent"


def route_after_validation(state: ShoppingState) -> str:
    """
    Decide whether the agent should search again
    or proceed to recommendation.
    """

    valid_products = state.get("validated_deals") or []
    retry_count = state.get("search_retry_count", 0)

    # Do not retry when the search API is unavailable.
    if state.get("serpapi_error_message"):
        return "price_validity"

    # Stop when sufficient eligible products are found.
    if len(valid_products) >= MIN_VALID_PRODUCTS:
        agent_logger.info(
            "Sufficient valid products found."
        )
        return "price_validity"

    # Stop when the maximum retry limit is reached.
    if retry_count >= MAX_SEARCH_RETRIES:
        agent_logger.info(
            "Maximum search retries reached."
        )
        return "price_validity"

    agent_logger.info(
        "Only %d valid products. Routing to query rewrite.",
        len(valid_products),
    )

    return "rewrite_query"
