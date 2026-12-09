
# BuySmart Agent

### An Intelligent, Explainable Agentic AI Shopping Assistant

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-green)
![Groq](https://img.shields.io/badge/Groq-GPT--OSS--120B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![SerpAPI](https://img.shields.io/badge/SerpAPI-Product_Search-blue)

BuySmart Agent is an agentic AI-powered shopping assistant that helps users discover, evaluate and compare products based on their budget, requirements and preferences.

The system combines stateful LangGraph orchestration, live product retrieval, adaptive query rewriting, deterministic recommendation scoring, evidence-aware pricing analysis and conversational product memory.

Unlike traditional shopping search systems, BuySmart Agent provides an explainable decision-making layer over retrieved product listings.

---

## Problem Statement

Online shopping platforms often present numerous product listings, making it difficult for users to:

- Identify products that satisfy their requirements.
- Compare products across different sellers.
- Recognize potentially misleading prices.
- Evaluate product quality within a fixed budget.
- Understand why one product is recommended over another.

BuySmart Agent addresses these challenges through an intelligent, preference-aware recommendation workflow.

---

## Key Features

### 1. Stateful Agentic Workflow

- LangGraph orchestration with 10 registered workflow nodes.
- Conditional routing for shopping requests, casual conversation and follow-up questions.
- Shared graph state for maintaining requirements, retrieved products and conversation context.
- Bounded iterative search when insufficient eligible products are found.

### 2. Dynamic Requirement Extraction

- Extracts product category, budget, specifications and user preferences.
- Distinguishes mandatory requirements from soft preferences.
- Supports category-specific clarification questions.
- Applies deterministic budget filtering before LLM-based validation.

### 3. Adaptive Product Retrieval

- Integrates SerpAPI Google Shopping for product retrieval.
- Processes up to 10 product listings per search.
- Supports a maximum of two adaptive retries.
- Aggregates unique listings across search attempts.
- Uses specification-oriented and product-family-oriented query rewriting.
- Applies Jaccard similarity to detect repetitive search queries.

### 4. Product Validation and Price Guardrails

- Filters products exceeding the user's maximum budget.
- Rejects irrelevant categories, accessories and unrelated products.
- Applies category-specific minimum plausible price thresholds.
- Identifies potentially misleading partial-payment listings.
- Flags preferences that cannot be verified from available evidence.

Price plausibility thresholds are configurable heuristics, not independently verified market prices.

### 5. Dynamic Preference-Aware Ranking

The recommendation engine adapts scoring weights according to the user's shopping priorities.

Four scoring profiles are supported:

- Balanced
- Budget Focused
- Performance Focused
- Quality Focused

The final ranking is calculated deterministically in Python.

### 6. Evidence-Aware Pricing Analysis

- Product peer grouping using Jaccard similarity.
- Median-based price comparison.
- Median Absolute Deviation (MAD).
- Modified Z-score-based price anomaly detection.
- Discount and review-based risk indicators.
- Evidence-adjusted pricing trust.
- Neutral trust scores when sufficient pricing evidence is unavailable.

Pricing risk is an advisory signal, not proof of fraud or seller reliability.

### 7. Conversational Product Intelligence

- Maintains previously retrieved products in session memory.
- Supports contextual product comparison and follow-up questions.
- Retrieves missing product specification evidence through Google Search.
- Provides source links when available.
- Caches specification evidence to reduce repeated external searches.

### 8. Explainable Recommendations

- One top recommendation and up to three alternatives.
- Transparent component-level recommendation scores.
- Dynamic scoring weight visualization.
- Pricing risk and evidence confidence indicators.
- Missing specification warnings.
- Duplicate product filtering.

### 9. LLM Observability

A custom usage tracking system records:

- Input tokens
- Output tokens
- Total tokens
- LLM calls
- Successful and failed calls
- SerpAPI search attempts
- Node-wise execution latency
- End-to-end response latency
- Estimated LLM inference cost
- Session-level usage statistics

---

## Application Screenshots

### 1. Conversational Interface

![BuySmart Agent Home](screenshots/01-home.png)

### 2. Intelligent Product Recommendations

![Product Recommendations](screenshots/02-recommendations.png)

### 3. LLM Observability and Performance Monitoring

![Performance Dashboard](screenshots/03-observability.png)

---

## System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Classify Message Type]

    B -->|Chitchat| Z[Return Response]
    B -->|Shopping| C[Classify Intent]

    C -->|Follow-up| D[Answer Follow-up]
    D --> E[Product Memory and Specification Evidence]
    E --> Z

    C -->|New Search| F[Parse Query]
    F --> G[Initialize Search]
    G --> H[Search Products using SerpAPI]

    H --> I[Validate Deals]
    I --> J{Sufficient Eligible Products or Retry Limit?}

    J -->|No| K[Rewrite Search Query]
    K --> H

    J -->|Yes or Search Error| L[Price Validity Analysis]
    L --> M[Synthesize and Rank Recommendations]
    M --> N[Streamlit Recommendation UI]
    N --> Z
```

The diagram presents the main execution routes.
Clarification handling is managed through the application UI.
Observability is integrated across workflow nodes and external API calls.

---

## LangGraph Workflow Nodes

| Node | Responsibility |
|---|---|
| classify_message_type | Distinguishes shopping requests from casual conversation |
| classify_intent | Identifies new searches and follow-up requests |
| answer_followup | Answers questions using product memory and external evidence |
| parse_query | Extracts requirements and scoring preferences |
| initialize_search | Resets search-specific state |
| search_products | Retrieves and aggregates product listings |
| validate_deals | Applies budget, plausibility and requirement validation |
| rewrite_query | Diversifies unsuccessful search queries |
| price_validity | Calculates pricing risk and evidence-adjusted trust |
| synthesize | Calculates final scores, ranks products and generates explanations |

---

## Recommendation Scoring

### Hybrid Match Score

The hybrid match score combines deterministic requirement matching with LLM-based semantic relevance.

```text
Hybrid Match = 0.70 × Requirement Match
             + 0.30 × Semantic Relevance
```

### Dynamic Scoring Profiles

| Component | Balanced | Budget | Performance | Quality |
|---|---:|---:|---:|---:|
| Hybrid Match | 40% | 30% | 60% | 35% |
| Product Rating | 15% | 10% | 10% | 25% |
| Review Count | 10% | 5% | 5% | 10% |
| Price Value | 20% | 40% | 15% | 10% |
| Pricing Trust | 15% | 15% | 10% | 20% |
| Total | 100% | 100% | 100% | 100% |

The final recommendation score is the weighted sum of these five normalized components.

A user's maximum budget remains a mandatory constraint regardless of the selected scoring profile.

### Rating Score

```text
Rating Score = (Rating / 5) × 100
```

### Review Score

Logarithmic normalization prevents very large review counts from dominating the ranking.

```text
Review Score = min(100, 25 × log10(Reviews + 1))
```

### Price Value

```text
Price Value = clamp(
    150 - 100 × Current Price / Peer Median,
    0,
    100
)
```

A neutral score of 50 is used when comparable pricing information is unavailable.

---

## Adaptive Query Rewriting

When insufficient eligible products are found, the workflow can rewrite the search query and retrieve additional candidates.

The retry mechanism uses:

1. Specification-oriented search.
2. Product-family-oriented search.
3. Jaccard similarity-based duplicate query detection.
4. Deterministic fallback queries.
5. A maximum of two retries.

Jaccard similarity is calculated using normalized query tokens:

```text
J(A, B) = |A intersection B| / |A union B|
```

A similarity threshold of 0.80 is used to identify nearly identical LLM-generated queries.

The objective is to improve retrieval diversity without changing the user's original constraints.

---

## Evidence-Adjusted Pricing Trust

The pricing engine evaluates signals such as:

- Excessive claimed discounts.
- Suspicious original-price ratios.
- Statistical price outliers.
- Low review counts.
- Low product ratings.

Pricing evidence confidence is estimated using available peer-price statistics, original prices, ratings and review counts.

```text
Adjusted Trust = 50 + C × (50 - Risk)
```

Where:

- C is evidence confidence normalized between 0 and 1.
- Risk is the calculated pricing risk score.
- Trust is bounded between 0 and 100.

When comparable pricing evidence is unavailable, pricing trust cannot exceed 50.

Evidence confidence is a heuristic score, not a calibrated probability.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Application logic |
| LangGraph | Stateful workflow orchestration |
| LangChain Core | Prompt templates and LLM integration |
| Groq | LLM inference |
| GPT-OSS-120B | Classification, reasoning and explanations |
| SerpAPI | Shopping retrieval and specification evidence |
| Pydantic | Structured output validation |
| Streamlit | Interactive application interface |
| python-dotenv | Environment variable management |
| Pytest / Python assertions | Validation testing |

---

## Experimental Results

The following results were observed during local prototype testing.

### Product Search Benchmark

Test query:

> Suggest a smartphone under ₹20,000.

| Metric | Observed Result |
|---|---:|
| End-to-end latency | 10.89 seconds |
| Input tokens | 3,704 |
| Output tokens | 2,018 |
| Total tokens | 5,722 |
| LLM calls | 4 |
| SerpAPI attempts | 1 |
| Estimated LLM cost | $0.002655 |
| Processed product listings | 10 |
| Budget-compliant listings | 9 |
| Validated listings | 9 |
| Distinct product titles | 8 |

### Retrieval Enhancement

- Increased candidate processing limit from 5 to 10 listings per search.
- Demonstrated processing of 10 candidates using one SerpAPI request.
- Introduced bounded adaptive search and query diversification.

### Specification Evidence Caching

In one repeated product comparison test:

- Initial specification retrieval required two external search attempts.
- Repeating the same comparison required zero additional searches when cached evidence was reused.
- Follow-up node latency decreased from approximately 9.38 seconds to 3.67 seconds in that test pair.

### Price Guardrail Testing

- Passed 11 out of 11 deterministic price plausibility test cases.
- Rejected implausibly low-priced gaming laptop listings.
- Returned a no-result response for an unrealistic ₹5,000 new gaming laptop request.

These results represent individual prototype tests, not production-level accuracy or average performance guarantees.

Estimated LLM cost uses configured model pricing rates and does not represent actual billing or total operating cost.

---

## Project Structure

```text
BuySmart-Agent/
|
|-- app.py
|-- README.md
|-- requirements.txt
|-- setup.py
|-- .env.example
|-- .gitignore
|-- test_price_guardrail.py
|
|-- src/
|   `-- shopping_agent/
|       |-- config.py
|       |
|       |-- graph/
|       |   |-- builder.py
|       |   |-- edges.py
|       |   `-- state.py
|       |
|       |-- nodes/
|       |   |-- classify_message_type.py
|       |   |-- classify_intent.py
|       |   |-- answer_followup.py
|       |   |-- parse_query.py
|       |   |-- search_products.py
|       |   |-- validate_deals.py
|       |   |-- rewrite_query.py
|       |   |-- price_validity.py
|       |   `-- synthesize.py
|       |
|       |-- services/
|       |   |-- groq_client.py
|       |   `-- serpapi_client.py
|       |
|       `-- utils/
|           |-- exceptions.py
|           |-- logger.py
|           |-- spec_options.py
|           `-- usage_tracker.py
|
`-- ui/
    |-- components.py
    `-- styles.py
```

---

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Groq API key
- SerpAPI API key

### 1. Clone the repository

Clone this repository using the URL provided by GitHub and open the project directory.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
GROQ_API_KEY=YOUR_KEY
SERPAPI_API_KEY=YOUR_KEY
```

API keys can be obtained from:

- Groq: https://console.groq.com/
- SerpAPI: https://serpapi.com/

Never commit actual API credentials.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

---

## Example Queries

### Product Discovery

- Suggest a smartphone under ₹20,000.
- Recommend a gaming laptop under ₹60,000.
- Find a smartphone under ₹15,000 with good battery life.
- Suggest an affordable laptop for programming.

### Contextual Follow-ups

- Which of these products is cheaper?
- Compare the top pick and first alternative.
- Which phone has a better battery?
- Compare their processors and storage.

### Casual Conversation

- Hello, what can you do?
- Thank you.

---

## Testing

Run the deterministic price guardrail tests:

```bash
python test_price_guardrail.py
```

Functional testing also covers:

- Budget enforcement.
- Adaptive search routing.
- Preference-aware scoring.
- Conversational product memory.
- Specification evidence retrieval.
- Duplicate filtering.
- Token and latency monitoring.

---

## Design Philosophy

BuySmart Agent combines LLM reasoning with deterministic engineering logic.

### LLM Responsibilities

- Understand natural-language requests.
- Extract product requirements.
- Classify conversation intent.
- Evaluate semantic relevance.
- Rewrite unsuccessful search queries.
- Generate natural-language explanations.

### Deterministic Python Responsibilities

- Enforce budget constraints.
- Apply price plausibility guardrails.
- Calculate query similarity.
- Control search retry limits.
- Calculate pricing risk.
- Calculate recommendation scores.
- Rank and deduplicate products.
- Maintain usage metrics.

This separation improves numerical consistency, transparency and control over the recommendation workflow.

---

## Limitations

- Recommendations depend on external listing quality.
- Product prices, availability and condition may change.
- Missing specifications can limit reliable product comparison.
- Price plausibility thresholds are manually configured heuristics.
- Title-based peer grouping may incorrectly associate product variants.
- LLM-generated explanations can occasionally contain unsupported claims.
- Specification caching may retain outdated information within a session.
- External API latency and rate limits affect response times.
- Usage tracking may require a fresh application process after development-time module reloads.
- The application is a recommendation prototype, not a purchasing or fraud-detection guarantee.

---

## Future Improvements

- Improved product condition and variant verification.
- Stronger evidence-grounded specification extraction.
- Asynchronous external API calls.
- Persistent conversation and specification caching.
- Automated regression testing and evaluation datasets.
- More robust observability across execution contexts.

---

## Acknowledgements

BuySmart Agent was developed as an extended and customized version of the Smart Shopping Agent project by Nishit Kumar.

Original reference repository:

https://github.com/nishit-12-kumar/Smart-Shopping-Agent

The original project provided the foundational shopping workflow, conversational architecture, pricing-risk analysis and recommendation system.

BuySmart Agent extends this foundation through:

- Strict budget enforcement and price plausibility guardrails.
- Adaptive search and strategy-based query rewriting.
- Jaccard-based query repetition detection.
- Dynamic preference-aware scoring profiles.
- Specification evidence retrieval and caching.
- Evidence-adjusted pricing trust.
- Distinct product recommendation filtering.
- Custom LLM token, cost and latency observability.
- Expanded retrieval coverage and validation testing.

Credit for the original implementation remains with its respective developer.
