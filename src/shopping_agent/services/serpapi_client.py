
from typing import List, Dict, Any
from serpapi import GoogleSearch

from src.shopping_agent.config import SERPAPI_API_KEY
from src.shopping_agent.utils.logger import agent_logger
from src.shopping_agent.utils.exceptions import SerpAPIError
from src.shopping_agent.utils.usage_tracker import (
    record_serpapi_call
)


MAX_SHOPPING_RESULTS = 10
MAX_SPEC_RESULTS = 5


class SerpApiClient:

    def __init__(self):
        self.api_key = SERPAPI_API_KEY

    def search_google_shopping(
        self,
        query: str
    ) -> List[Dict[str, Any]]:

        agent_logger.info(
            "Initiating SerpAPI Google Shopping search for: '%s'",
            query
        )

        params = {
            "engine": "google_shopping",
            "q": query,
            "hl": "en",
            "gl": "in",
            "api_key": self.api_key,
            "num": MAX_SHOPPING_RESULTS,
        }

        try:

            search = GoogleSearch(params)

            record_serpapi_call()

            results = search.get_dict()

        except Exception as e:

            agent_logger.error(
                "Failed to connect to SerpAPI: %s",
                str(e),
                exc_info=True
            )

            raise SerpAPIError(
                f"Could not reach SerpAPI: {str(e)}"
            ) from e

        if "error" in results:

            error_msg = results["error"]

            agent_logger.error(
                "SerpAPI returned an error: %s",
                error_msg
            )

            raise SerpAPIError(error_msg)

        shopping_results = results.get(
            "shopping_results", []
        )

        if not shopping_results:

            agent_logger.warning(
                "SerpAPI returned empty shopping results."
            )

            return []

        agent_logger.info(
            "Shopping results available: %d | Processing limit: %d",
            len(shopping_results),
            MAX_SHOPPING_RESULTS
        )

        parsed_results = []

        for item in shopping_results[:MAX_SHOPPING_RESULTS]:

            link = (
                item.get("product_link")
                or item.get("link")
            )

            parsed_results.append({
                "title": item.get("title"),
                "price": item.get("extracted_price"),
                "original_price": item.get(
                    "extracted_original_price"
                ),
                "link": link,
                "source": item.get("source"),
                "rating": item.get("rating"),
                "reviews": item.get("reviews"),
                "thumbnail": item.get("thumbnail"),
            })

            if not link:

                agent_logger.warning(
                    "No product link found for '%s'. "
                    "UI will use a search URL.",
                    item.get("title")
                )

        agent_logger.info(
            "Successfully retrieved %d products from SerpAPI.",
            len(parsed_results)
        )

        return parsed_results

    def search_google_specs(
        self,
        query: str
    ) -> List[Dict[str, Any]]:

        """Retrieve specification evidence from Google."""

        agent_logger.info(
            "Specification search: %s",
            query
        )

        params = {
            "engine": "google",
            "q": query,
            "hl": "en",
            "gl": "in",
            "api_key": self.api_key,
            "num": MAX_SPEC_RESULTS,
        }

        try:

            search = GoogleSearch(params)

            record_serpapi_call()

            results = search.get_dict()

        except Exception as e:

            raise SerpAPIError(
                "Specification search failed."
            ) from e

        if "error" in results:

            raise SerpAPIError(results["error"])

        evidence = []

        for item in results.get(
            "organic_results", []
        )[:MAX_SPEC_RESULTS]:

            snippet = item.get("snippet")
            link = item.get("link")

            if snippet and link:

                evidence.append({
                    "title": item.get("title", ""),
                    "snippet": snippet,
                    "link": link,
                })

        agent_logger.info(
            "Retrieved %d specification sources.",
            len(evidence)
        )

        return evidence
