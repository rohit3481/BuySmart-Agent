from typing import TypedDict, List, Dict, Any, Optional


class ProductSummary(TypedDict):
    # Basic product details and pricing information.
    id: str
    title: str
    price: Optional[float]
    rating: Optional[float]
    reviews: Optional[int]

    # LLM-based semantic relevance score.
    confidence_score: Optional[float]

    # Score based on how well the product matches user requirements.
    requirement_match_score: Optional[float]

    # Backward-compatible requirement-match score field.
    deterministic_match_score: Optional[float]

    # Hybrid score: 70% requirement match + 30% semantic relevance.
    hybrid_match_score: Optional[float]

    # Final score: 50% hybrid match, 15% rating, 10% reviews, 10% price value, 15% pricing trust.
    recommendation_score: Optional[float]

    # Product pricing risk assessment.
    pricing_risk_score: Optional[float]
    pricing_risk_level: Optional[str]
    is_suspicious_pricing: Optional[bool]


class SearchTurn(TypedDict):
    """Stores a previous search query and its product summaries."""

    query: str
    products: List[ProductSummary]


class ShoppingState(TypedDict):

    # Latest user message.
    user_query: str

    # Indicates whether more information is needed before searching.
    clarification_needed: bool

    # Structured search details such as category, budget, and product reference.
    search_params: Optional[Dict[str, Any]]

    # =========================================================================
    # SEARCH / PRODUCT PROCESSING
    # =========================================================================

    # Raw product listings retrieved from SerpAPI or a fallback source.
    raw_products: List[Dict[str, Any]]

    # Error message returned when a SerpAPI request fails.
    serpapi_error_message: Optional[str]

    # Products processed through validation, requirement matching, and pricing checks.
    validated_deals: List[Dict[str, Any]]

    # =========================================================================
    # DYNAMIC REQUIREMENT ANALYSIS
    # =========================================================================

    # Requirements dynamically extracted from the user's query.
    extracted_requirements: List[Dict[str, Any]]

    # Product category inferred from the user's request.
    detected_product_category: Optional[str]

    # =========================================================================
    # AGENT ROUTING
    # =========================================================================

    # Classifies the message as CHITCHAT or SHOPPING.
    message_type: str

    # Identifies the request as NEW or FOLLOW_UP.
    intent: str

    # =========================================================================
    # FINAL OUTPUT
    # =========================================================================

    # Final natural-language response shown to the user.
    final_recommendation: str

    # Structured output containing recommendations, scores, and pricing details.
    structured_recommendation: Optional[Dict[str, Any]]

    # Collects non-fatal errors encountered during workflow execution.
    errors: List[str]

    # =========================================================================
    # MULTI-TURN MEMORY
    # =========================================================================

    # Stores conversation details across multiple turns.
    conversation_history: List[Dict[str, Any]]

    # Stores full product details from the most recent search.
    last_shown_deals: List[Dict[str, Any]]

    # Stores compact summaries of recent searches for follow-up reference resolution.
    search_history: List[SearchTurn]

    # =========================================================================
    # LONG-TERM PRODUCT MEMORY
    # =========================================================================

    # Stores full product records indexed by stable session-level product IDs.
    product_memory: Dict[str, Dict[str, Any]]

    # =========================================================================
    # SEARCH COUNTER
    # =========================================================================

    # Tracks total searches to maintain unique product IDs across the session.
    search_turn_count: int

    # Adaptive search information
    search_retry_count: int
    attempted_search_queries: List[str]

    # Dynamic preference-based scoring
    preference_profile: str
        # Adaptive search information
    search_retry_count: int
    attempted_search_queries: List[str]