
from typing import List, Literal, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from src.shopping_agent.graph.state import ShoppingState
from src.shopping_agent.services.groq_client import get_groq_llm
from src.shopping_agent.utils.logger import agent_logger


class QueryRequirement(BaseModel):
    attribute: str = Field(
        description="Requirement attribute such as budget, brand, RAM or size."
    )

    value: str = Field(
        description="The value requested by the user."
    )

    requirement_type: Literal["hard", "preference"] = Field(
        description="hard = must-have; preference = nice-to-have."
    )

    importance: int = Field(
        ge=1,
        le=10,
        description="Importance of the requirement."
    )


class QueryAnalysis(BaseModel):

    category: Optional[str] = Field(
        default=None,
        description="Broad product category."
    )

    requirements: List[QueryRequirement] = Field(
        default_factory=list,
        description="Explicit user requirements."
    )

    missing_information: List[str] = Field(
        default_factory=list,
        description="Important missing information."
    )

    needs_clarification: bool = Field(
        description="Whether clarification is required."
    )

    preference_profile: Literal[
        "balanced",
        "budget",
        "performance",
        "quality"
    ] = Field(
        default="balanced",
        description="The user's primary purchasing priority."
    )


def parse_query_node(state: ShoppingState) -> ShoppingState:

    agent_logger.info(
        "Entering parse_query_node with query: %s",
        state.get("user_query", "")
    )

    # Reset profile for every new product search.
    state["preference_profile"] = "balanced"

    try:

        query = state.get("user_query", "").strip()

        if not query:
            state["clarification_needed"] = True
            state["search_params"] = None
            state["extracted_requirements"] = []
            state["detected_product_category"] = None
            return state

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
You are the query-understanding component of
BuySmart Agent, an intelligent shopping assistant.

Analyze the user's shopping request and determine:

1. The broad product category.
2. Important explicitly stated requirements.
3. Missing information needed for useful search.
4. Whether clarification is necessary.
5. The user's primary purchasing priority.

REQUIREMENT ANALYSIS:

- Remain category-agnostic.
- Do not assume every product requires RAM,
  storage, processor, size or color.
- Extract requirements based on the actual
  product category.
- Only extract explicitly stated requirements.
- Never invent requirements or values.
- Hard requirements are mandatory.
- Preferences are desirable but not mandatory.
- An explicitly stated maximum budget is a
  hard requirement.
- Do not ask unnecessary clarification questions.
- If enough information exists for a useful
  search, needs_clarification must be false.
- If the request is too broad, identify only
  the genuinely important missing information.

PURCHASING PRIORITY:

Select exactly one preference_profile:

1. balanced:
   The user has no dominant purchasing priority
   or has several equally important preferences.

2. budget:
   The user prioritizes affordability, savings,
   lowest price or value for money.

3. performance:
   The user prioritizes functionality,
   technical specifications, speed, battery
   life, gaming performance or other capabilities.

4. quality:
   The user prioritizes reliability, durability,
   trusted products, ratings or customer reviews.

IMPORTANT PROFILE RULES:

- A maximum budget alone does not mean the
  user is budget-focused.
- A product requirement alone does not always
  establish a dominant purchasing priority.
- If the user clearly prioritizes a particular
  capability, select performance.
- If no dominant priority can be identified,
  select balanced.
- Never infer purchasing priorities from
  demographic stereotypes.
- Never relax hard requirements based on
  the selected profile.

EXAMPLES:

"Find me a laptop under 60000."
Profile: balanced

"Find me the cheapest reliable laptop."
Profile: budget

"Gaming laptop under 80000.
Performance is my main priority."
Profile: performance

"Find durable headphones with excellent
customer reviews."
Profile: quality

"Find a smartphone under 20000.
Battery life is my main priority."
Profile: performance

Return the structured query analysis.
""".strip(),
            ),
            (
                "human",
                "User shopping query: {query}",
            ),
        ])

        llm = get_groq_llm()

        structured_llm = llm.with_structured_output(
            QueryAnalysis
        )

        chain = prompt | structured_llm

        result: QueryAnalysis = chain.invoke({
            "query": query
        })

        extracted_requirements = [
            requirement.model_dump()
            for requirement in result.requirements
        ]

        state["extracted_requirements"] = (
            extracted_requirements
        )

        state["detected_product_category"] = (
            result.category
        )

        state["clarification_needed"] = (
            result.needs_clarification
        )

        state["preference_profile"] = (
            result.preference_profile
        )

        state["search_params"] = {
            "query": query,
            "category": result.category,
            "requirements": extracted_requirements,
            "missing_information": result.missing_information,
        }

        agent_logger.info(
            "Query analysis: category=%s requirements=%d "
            "missing=%s clarification=%s profile=%s",
            result.category,
            len(extracted_requirements),
            result.missing_information,
            result.needs_clarification,
            result.preference_profile,
        )

    except Exception as e:

        agent_logger.error(
            "Error in parse_query_node: %s",
            str(e),
            exc_info=True,
        )

        state["clarification_needed"] = True
        state["search_params"] = None
        state["extracted_requirements"] = []
        state["detected_product_category"] = None
        state["preference_profile"] = "balanced"

    return state
