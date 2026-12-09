
from src.shopping_agent.graph.state import ShoppingState
from src.shopping_agent.services.serpapi_client import SerpApiClient
from src.shopping_agent.utils.exceptions import SerpAPIError
from src.shopping_agent.utils.logger import agent_logger


_QUOTA_INDICATORS = (
    "run out of searches",
    "exceeded",
    "quota",
    "usage limit",
)


def _is_quota_error(message: str) -> bool:

    lowered = message.lower()

    return any(
        indicator in lowered
        for indicator in _QUOTA_INDICATORS
    )


def _merge_products(existing, incoming):
    """
    Merge product results across search attempts
    while removing duplicate listings.
    """

    merged = []
    seen = set()

    for product in existing + incoming:

        key = (
            str(product.get("title") or "").strip().lower(),
            str(product.get("source") or "").strip().lower(),
            str(product.get("price")),
        )

        if key in seen:
            continue

        seen.add(key)
        merged.append(product)

    return merged


def search_products_node(state: ShoppingState) -> ShoppingState:

    agent_logger.info(
        "Entering search_products_node."
    )

    state["serpapi_error_message"] = None

    try:

        search_params = state.get("search_params") or {}

        search_query = search_params.get("query")

        if not search_query:

            state.setdefault("errors", []).append(
                "Missing search parameters."
            )

            return state

        retry_count = state.get(
            "search_retry_count",
            0,
        )

        attempted_queries = list(
            state.get("attempted_search_queries") or []
        )

        attempted_queries.append(search_query)

        state["attempted_search_queries"] = attempted_queries

        agent_logger.info(
            "Search attempt %d: %s",
            retry_count + 1,
            search_query,
        )

        client = SerpApiClient()

        products = client.search_google_shopping(
            search_query
        )

        # Preserve products retrieved during earlier
        # attempts instead of losing useful results.

        previous_products = (
            state.get("raw_products") or []
        )

        state["raw_products"] = _merge_products(
            previous_products,
            products,
        )

        agent_logger.info(
            "New products: %d | Total unique products: %d",
            len(products),
            len(state["raw_products"]),
        )

        if not products:

            agent_logger.warning(
                "No products found for this search attempt."
            )

    except SerpAPIError as exc:

        error_text = str(exc)

        agent_logger.error(
            "SerpAPI unavailable: %s",
            error_text,
        )

        if _is_quota_error(error_text):

            state["serpapi_error_message"] = (
                "SerpAPI search quota has been exhausted. "
                "Please try again when the quota resets."
            )

        else:

            state["serpapi_error_message"] = (
                "Live product search is temporarily unavailable. "
                "Please try again later."
            )

        state.setdefault("errors", []).append(
            f"SerpAPI failure: {error_text}"
        )

    except Exception as exc:

        agent_logger.error(
            "Search node failed: %s",
            exc,
            exc_info=True,
        )

        state["serpapi_error_message"] = (
            "Product search failed. Please try again later."
        )

        state.setdefault("errors", []).append(
            f"Search node failed: {exc}"
        )

    return state
