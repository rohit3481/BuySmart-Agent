"""
Streamlit chat UI for the BuySmart Agent.
"""

import time

import streamlit as st

from src.shopping_agent.utils.usage_tracker import (
    start_tracking,
    stop_tracking,
)

from src.shopping_agent.graph.builder import build_graph
from src.shopping_agent.graph.state import ShoppingState
from src.shopping_agent.utils.logger import (
    agent_logger,
    start_new_conversation_log,
)
from src.shopping_agent.utils.spec_options import (
    generate_spec_options,
    SKIP_LABEL,
    OTHER_LABEL,
)

from ui.styles import CHAT_CSS
from ui.components import render_recommendation_card


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="BuySmart Agent",
    page_icon="🛒",
    layout="wide",
)

st.markdown(CHAT_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------
# Initial State
# ---------------------------------------------------------


# PHASE 6 OBSERVABILITY

# Optional paid-equivalent prices in USD per million
# tokens. Configure only after verifying provider rates.

MODEL_PRICES = {
    "openai/gpt-oss-120b": {
        "input": 0.33,
        "output": 0.71,
    }
}


def estimate_llm_cost(metrics):

    total_cost = 0.0

    for call in metrics.get("call_details", []):

        if call.get("status") != "success":
            return None

        rates = MODEL_PRICES.get(
            call.get("model")
        )

        input_tokens = call.get("input_tokens")
        output_tokens = call.get("output_tokens")

        if (
            not rates
            or rates["input"] is None
            or rates["output"] is None
            or input_tokens is None
            or output_tokens is None
        ):
            return None

        total_cost += (
            input_tokens * rates["input"]
            + output_tokens * rates["output"]
        ) / 1_000_000

    return total_cost


def save_usage_metrics(tracker, operation):

    metrics = tracker.snapshot()

    metrics["operation"] = operation

    metrics["estimated_cost"] = (
        estimate_llm_cost(metrics)
    )

    st.session_state.usage_history.append(
        metrics
    )

    agent_logger.info(
        "Usage metrics | Operation=%s | "
        "LLM calls=%d | Input=%d | Output=%d | "
        "Total=%d | SerpAPI=%d | Latency=%.3fs",
        operation,
        metrics["llm_calls"],
        metrics["input_tokens"],
        metrics["output_tokens"],
        metrics["total_tokens"],
        metrics["serpapi_calls"],
        metrics["total_latency"],
    )


def render_usage_dashboard():

    st.divider()

    st.header("📊 Agent Performance")

    history = st.session_state.usage_history

    if not history:

        st.caption(
            "Submit a query to view performance metrics."
        )

        return

    latest = history[-1]

    st.caption(
        "Latest operation: "
        + latest.get("operation", "Agent query")
    )

    incomplete = (
        latest["missing_usage_calls"] > 0
        or latest["failed_calls"] > 0
        or latest["llm_calls"] != (
            latest["successful_calls"]
            + latest["failed_calls"]
        )
    )

    def token_display(key):

        if (
            incomplete
            and latest[key] == 0
        ):
            return "N/A"

        value = f"{latest[key]:,}"

        if incomplete:
            value += "+"

        return value

    col1, col2 = st.columns(2)

    col1.metric(
        "Input tokens",
        token_display("input_tokens")
    )

    col2.metric(
        "Output tokens",
        token_display("output_tokens")
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total tokens",
        token_display("total_tokens")
    )

    col2.metric(
        "LLM calls",
        latest["llm_calls"]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "SerpAPI attempts",
        latest["serpapi_calls"]
    )

    col2.metric(
        "Latency",
        f'{latest["total_latency"]:.2f}s'
    )

    cost = latest.get("estimated_cost")

    st.metric(
        "Estimated paid LLM cost",
        f"${cost:.6f}"
        if cost is not None
        else "N/A"
    )

    st.caption(
        "Estimated cost is not actual billing. "
        "SerpAPI attempts are not confirmed billed credits."
    )

    if incomplete:

        st.warning(
            "Some LLM usage metadata is unavailable. "
            "Token totals may be incomplete."
        )

    if latest["failed_calls"]:

        st.warning(
            f'{latest["failed_calls"]} LLM calls failed.'
        )

    with st.expander("Node-wise execution time"):

        timings = latest.get("node_timings", {})

        if timings:

            maximum = max(
                max(timings.values()),
                0.0001
            )

            for node, seconds in timings.items():

                st.caption(
                    f"{node}: {seconds:.3f}s"
                )

                st.progress(
                    min(1.0, seconds / maximum)
                )

        else:

            st.caption(
                "No graph node timings recorded."
            )

    with st.expander("LLM call details"):

        st.write(
            "Successful calls:",
            latest["successful_calls"]
        )

        st.write(
            "Failed calls:",
            latest["failed_calls"]
        )

        st.write(
            "Missing token metadata:",
            latest["missing_usage_calls"]
        )

        st.write(
            "Cumulative LLM latency:",
            f'{latest["llm_latency"]:.3f}s'
        )

        if latest["call_details"]:

            st.dataframe(
                latest["call_details"],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    st.subheader("Session totals")

    queries = sum(
        item.get("operation") == "Agent query"
        for item in history
    )

    tokens = sum(
        item["total_tokens"]
        for item in history
    )

    llm_calls = sum(
        item["llm_calls"]
        for item in history
    )

    serp_calls = sum(
        item["serpapi_calls"]
        for item in history
    )

    col1, col2 = st.columns(2)

    col1.metric("Queries", queries)

    col2.metric(
        "Recorded tokens",
        f"{tokens:,}"
    )

    col1, col2 = st.columns(2)

    col1.metric("LLM calls", llm_calls)

    col2.metric("Search attempts", serp_calls)

    st.caption(
        "Session totals include clarification operations."
    )

    costs = [
        item.get("estimated_cost")
        for item in history
    ]

    if all(cost is not None for cost in costs):

        st.metric(
            "Session estimated LLM cost",
            f"${sum(costs):.6f}"
        )

    else:

        st.caption(
            "Complete session cost estimate unavailable."
        )


def make_initial_state() -> ShoppingState:
    """
    Builds a fresh ShoppingState.

    This is used both:
    1. when the application starts for the first time
    2. when the user clicks "Reset Conversation"

    Keeping the state construction in one place ensures that any new
    ShoppingState field is initialized consistently.
    """

    return ShoppingState(
        user_query="",
        clarification_needed=False,
        search_params=None,
        raw_products=[],
        serpapi_error_message=None,
        validated_deals=[],
        message_type="",
        final_recommendation="",
        structured_recommendation=None,
        errors=[],

        # -------------------------------------------------
        # Multi-turn memory
        # -------------------------------------------------

        conversation_history=[],
        last_shown_deals=[],
        search_history=[],

        # NEW:
        # Stores full product information for every product
        # remembered during this session, indexed by IDs such as
        # s1p1, s1p2, s2p1, etc.
        #
        # Example:
        # {
        #     "s1p1": {...full HP Victus data...},
        #     "s1p2": {...full Lenovo LOQ data...},
        #     "s2p1": {...full MacBook data...}
        # }
        product_memory={},

        # Total number of searches performed in this session.
        # This is never trimmed and is used to create unique IDs.
        search_turn_count=0,

        intent="NEW",
        preference_profile="balanced",
        search_retry_count=0,
        attempted_search_queries=[],
    )


# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------

if "log_session_started" not in st.session_state:
    start_new_conversation_log()
    st.session_state.log_session_started = True


if "agent" not in st.session_state:
    with st.spinner("Initializing Agentic Brain..."):
        # Stores the compiled LangGraph.
        st.session_state.agent = build_graph()


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm BuySmart, your AI shopping assistant. "
                "What are you looking to buy today? "
                "(e.g., 'I want to buy a coding laptop under 60k')"
            ),
        }
    ]


if "graph_state" not in st.session_state:
    st.session_state.graph_state = make_initial_state()


# Makes quick-action buttons work -> rerun the app with the chip prompt set,
# so the next turn uses it as the user query.
if "pending_chip_prompt" not in st.session_state:
    st.session_state.pending_chip_prompt = None


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

if "usage_history" not in st.session_state:
    st.session_state.usage_history = []


with st.sidebar:
    st.header("⚙️ System Architecture")

    st.markdown(
        """
        **An Agentic AI Project**
        * **Orchestration:** LangGraph
        * **Reasoning:** Groq (GPT-OSS-120B)
        * **Data:** SerpAPI (Google Shopping)
        """
    )

    render_usage_dashboard()

    if st.button(
        "Reset Conversation",
        key="reset_conversation_btn_sidebar",
    ):
        st.session_state.messages = [st.session_state.messages[0]]

        # make_initial_state() now also resets product_memory.
        st.session_state.graph_state = make_initial_state()
        st.session_state.usage_history = []

        st.session_state.pop(
            "dynamic_spec_fields", None
        )

        st.session_state.pop(
            "spec_query_cache", None
        )

        # A new conversation restarts product IDs (s1p1, s1p2, ...), so
        # discard any calculation cards that were open in the previous chat.
        for key in list(st.session_state.keys()):
            if str(key).startswith("ssa_score_calc_open_"):
                del st.session_state[key]

        start_new_conversation_log()
        st.rerun()


# ---------------------------------------------------------
# Main Chat Interface
# ---------------------------------------------------------

st.title("🛒 BuySmart Agent")


# Render existing chat history
for msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):

        if msg.get("structured"):
            render_recommendation_card(
                msg["structured"],
                last_shown_deals=msg.get("last_shown_deals", []),
                render_key=f"history_{msg_idx}",
            )

        else:
            st.markdown(msg["content"])


# ---------------------------------------------------------
# Agent Pipeline
# ---------------------------------------------------------

def run_agent_pipeline(user_input_query):
    st.session_state.graph_state["user_query"] = user_input_query

    # Clear transient error fields for the new turn.
    st.session_state.graph_state["errors"] = []
    st.session_state.graph_state["serpapi_error_message"] = None

    with st.chat_message("assistant"):
        text_placeholder = st.empty()
        full_response = ""

        with st.status(
            "Agent is reasoning...",
            expanded=True,
        ) as status:

            try:
                final_state = None

                for mode, payload in st.session_state.agent.stream(
                    st.session_state.graph_state,
                    stream_mode=["updates", "messages"],
                ):

                    if mode == "updates":

                        for node_name, state in payload.items():
                            st.write(
                                f"✅ Completed: **{node_name}**"
                            )

                            final_state = state

                    elif mode == "messages":

                        chunk, metadata = payload

                        # NOTE:
                        # "synthesize" no longer streams because its
                        # structured output cannot stream token-by-token.
                        #
                        # answer_followup still streams live.
                        if (
                            metadata.get("langgraph_node")
                            == "answer_followup"
                        ):
                            full_response += chunk.content

                            text_placeholder.markdown(
                                full_response + "▌"
                            )

                            

                if final_state:
                    st.session_state.graph_state = final_state

                status.update(
                    label="Reasoning complete!",
                    state="complete",
                    expanded=False,
                )

            except Exception as e:
                agent_logger.error(
                    f"Streamlit UI encountered graph error: {str(e)}",
                    exc_info=True,
                )

                status.update(
                    label="Execution failed",
                    state="error",
                    expanded=True,
                )

                st.write(f"❌ Error: {str(e)}")
                return

        structured = (
            st.session_state.graph_state
            .get("structured_recommendation")
        )

        plain_recommendation = (
            st.session_state.graph_state
            .get("final_recommendation", "")
        )

        clarification_needed = (
            st.session_state.graph_state
            .get("clarification_needed")
        )

        if structured and not clarification_needed:

            # This was a fresh search -> render the full card.
            last_shown_deals = (
                st.session_state.graph_state
                .get("last_shown_deals", [])
            )

            text_placeholder.empty()

            render_recommendation_card(
                structured,
                last_shown_deals=last_shown_deals,
                render_key="live",
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "structured": structured,

                    # Snapshot, not a live reference, so a later search
                    # overwriting state["last_shown_deals"] cannot
                    # retroactively change the displayed older turn.
                    "last_shown_deals": list(last_shown_deals),
                }
            )

        elif plain_recommendation and not clarification_needed:

            # This was a follow-up answer -> plain streamed text,
            # no recommendation card.
            text_placeholder.markdown(
                plain_recommendation
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": plain_recommendation,
                }
            )

        else:
            text_placeholder.empty()


# ---------------------------------------------------------
# User Message Submission
# ---------------------------------------------------------

def submit_user_message(
    display_text: str,
    agent_query: str = None,
):
    """
    Append a user turn, render it immediately, run the pipeline,
    then rerun the app.
    """

    st.session_state.messages.append(
        {
            "role": "user",
            "content": display_text,
        }
    )

    with st.chat_message("user"):
        st.markdown(display_text)

    tracker, tracking_token = start_tracking()

    try:

        run_agent_pipeline(
            agent_query
            if agent_query is not None
            else display_text
        )

    finally:

        stop_tracking(tracking_token)

        save_usage_metrics(
            tracker,
            "Agent query"
        )

    st.rerun()


# ---------------------------------------------------------
# Dynamic Configuration Form
# ---------------------------------------------------------

if st.session_state.graph_state.get(
    "clarification_needed"
):

    last_query = (
        st.session_state.graph_state
        .get("user_query", "")
    )

    if (
        "dynamic_spec_fields"
        not in st.session_state
        or st.session_state.get("spec_query_cache")
        != last_query
    ):

        with st.spinner(
            "Figuring out what specs matter for this..."
        ):

            tracker, tracking_token = start_tracking()

            try:

                st.session_state.dynamic_spec_fields = (
                    generate_spec_options(last_query)
                )

            finally:

                stop_tracking(tracking_token)

                save_usage_metrics(
                    tracker,
                    "Clarification options"
                )

            st.session_state.spec_query_cache = last_query

    spec_fields = st.session_state.dynamic_spec_fields

    st.info(
        "🔧 Customize your specifications below. "
        "Choose 'Skip / Don't Know' for any option "
        "you're not sure about."
    )

    field_names = list(spec_fields.keys())
    selections = {}

    col1, col2 = st.columns(2)

    for i, field_name in enumerate(field_names):

        target_col = (
            col1 if i % 2 == 0 else col2
        )

        with target_col:

            choice = st.selectbox(
                field_name,
                spec_fields[field_name],
                key=f"select_{i}_{field_name}",
            )

            selections[field_name] = choice

            if choice == OTHER_LABEL:

                custom_value = st.text_input(
                    "Type your answer",
                    key=f"custom_{i}_{field_name}",
                    placeholder=(
                        f"e.g. your specific "
                        f"{field_name.lower()}"
                    ),
                )

                if custom_value.strip():
                    selections[field_name] = (
                        custom_value.strip()
                    )

    free_text_value = st.text_input(
        "Anything else specific? (optional)",
        placeholder=(
            "e.g. lightweight, good battery life, "
            "budget-friendly..."
        ),
        key="free_text_extra",
    )

    if st.button(
        "Apply Configuration & Search",
        key="apply_config_btn",
    ):

        chosen_specs = [
            v
            for v in selections.values()
            if v not in (
                SKIP_LABEL,
                OTHER_LABEL,
            )
        ]

        if free_text_value:
            chosen_specs.append(
                free_text_value.strip()
            )

        spec_string = ", ".join(chosen_specs)

        refined_query = (
            f"{st.session_state.graph_state['user_query']} "
            f"with {spec_string}"
            if chosen_specs
            else st.session_state.graph_state["user_query"]
        )

        st.session_state.graph_state[
            "clarification_needed"
        ] = False

        st.session_state.pop(
            "dynamic_spec_fields",
            None,
        )

        st.session_state.pop(
            "spec_query_cache",
            None,
        )

        submit_user_message(
            display_text=(
                f"Applied specs: "
                f"{spec_string if chosen_specs else 'No preference (Skipped all)'}"
            ),
            agent_query=refined_query,
        )


# ---------------------------------------------------------
# Handle Follow-up Chip Click
# ---------------------------------------------------------

if st.session_state.pending_chip_prompt:

    chip_prompt = (
        st.session_state.pending_chip_prompt
    )

    st.session_state.pending_chip_prompt = None

    submit_user_message(chip_prompt)


# ---------------------------------------------------------
# Regular Text Chat Box Input
# ---------------------------------------------------------

if prompt := st.chat_input(
    "Ask for a product or provide more details...",
    disabled=st.session_state.graph_state.get(
        "clarification_needed",
        False,
    ),
):

    submit_user_message(prompt)