# BuySmart Agent — Intelligent Agentic AI Shopping Assistant

[![Streamlit Demo](https://img.shields.io/badge/Streamlit-Demo-FF4B4B?logo=streamlit&logoColor=white)](http://localhost:8501)

## Project Overview

BuySmart Agent is an intelligent, explainable Agentic AI shopping assistant that helps users discover, evaluate and compare products based on their budget, requirements and personal preferences.

The system integrates stateful LangGraph orchestration, real-time product retrieval, adaptive query rewriting, preference-aware recommendation scoring, evidence-based pricing analysis and conversational memory.

Unlike traditional shopping search systems, BuySmart Agent combines LLM-based reasoning with deterministic engineering logic to provide personalized, transparent and context-aware product recommendations.

## Problem Statement

Online shopping platforms often present numerous product listings, making it difficult for users to:

- Identify products that satisfy their requirements.
- Compare products across different sellers.
- Recognize potentially misleading prices and discounts.
- Evaluate product quality within a fixed budget.
- Understand why one product is recommended over another.

BuySmart Agent addresses these challenges through an intelligent, adaptive and explainable product recommendation workflow.

## Key Features

- **Stateful Agentic Workflow:** Implements a LangGraph-based architecture with 10 registered workflow nodes, conditional routing and iterative execution.

- **Intelligent Requirement Extraction:** Extracts product categories, budget constraints, technical specifications and user preferences from natural-language queries.

- **Real-Time Product Retrieval:** Integrates SerpAPI Google Shopping to retrieve current product listings, prices, ratings, reviews and seller information.

- **Adaptive Search:** Automatically rewrites search queries and retrieves additional candidates when initial search results are insufficient, with a maximum of two retries.

- **Strict Budget Enforcement:** Applies deterministic budget filtering and rejects irrelevant products, accessories and implausible listings.

- **Dynamic Recommendation Scoring:** Supports Balanced, Budget Focused, Performance Focused and Quality Focused scoring profiles.

- **Pricing Intelligence:** Uses statistical price analysis, peer comparison and evidence-adjusted trust scores to identify potentially misleading listings.

- **Conversational Product Memory:** Maintains previously retrieved products and supports contextual follow-up questions and product comparisons.

- **External Specification Retrieval:** Retrieves missing product specifications through Google Search and caches evidence to reduce repeated API calls.

- **Explainable Recommendations:** Provides transparent recommendation scores, scoring weights, pricing risk indicators and missing specification warnings.

- **LLM Observability:** Tracks token consumption, API calls, execution latency, search attempts and estimated inference costs.

- **Interactive Dashboard:** Streamlit-based conversational interface with product recommendations, comparison features and performance monitoring.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Agentic AI Framework | LangGraph |
| LLM Framework | LangChain Core |
| Large Language Model | GPT-OSS 120B |
| LLM Inference | Groq |
| Product Retrieval | SerpAPI Google Shopping |
| Specification Retrieval | SerpAPI Google Search |
| Structured Output Validation | Pydantic |
| Statistical Analysis | Python, Jaccard Similarity, MAD |
| Conversational Memory | Graph State and Streamlit Session State |
| User Interface | Streamlit |
| Environment Management | python-dotenv |
| Testing | Python Assertions / Pytest |

## System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Classify Message Type]

    B -->|Chitchat| Z[Return Response]
    B -->|Shopping Request| C[Classify Intent]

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
    M --> N[Streamlit Recommendation Interface]
    N --> Z
```

The architecture combines sequential, conditional and iterative workflows to support intelligent product discovery and contextual conversations.

Clarification handling is managed through the application interface, while observability is integrated across workflow nodes and external API calls.

## LangGraph Workflow

The application uses 10 registered workflow nodes, each responsible for a specific stage of the recommendation process.

| Workflow Node | Responsibility |
|---|---|
| `classify_message_type` | Distinguishes shopping requests from casual conversation |
| `classify_intent` | Identifies new searches and contextual follow-up requests |
| `answer_followup` | Answers questions using product memory and external evidence |
| `parse_query` | Extracts requirements, constraints and scoring preferences |
| `initialize_search` | Initializes and resets search-specific state |
| `search_products` | Retrieves and aggregates product listings |
| `validate_deals` | Applies budget, category and requirement validation |
| `rewrite_query` | Generates alternative queries when retrieval is insufficient |
| `price_validity` | Evaluates pricing risk and evidence-adjusted trust |
| `synthesize` | Calculates recommendation scores, ranks products and generates explanations |

## Technical Highlights

### 1. Stateful Agentic Orchestration

Uses LangGraph to manage application execution through shared state, workflow nodes, edges and conditional routing.

The graph maintains:

- User requirements and budget constraints.
- Product categories and specifications.
- Retrieved and validated product listings.
- Search queries and retry counts.
- Recommendation scores and pricing evidence.
- Conversational context.

This architecture enables controlled execution, contextual decision-making and bounded iterative search.

### 2. Intelligent Requirement Extraction

Uses structured LLM outputs to convert natural-language shopping requests into actionable product requirements.

The system distinguishes between:

- Mandatory requirements.
- Maximum budget constraints.
- Technical specifications.
- Soft preferences.
- Recommendation priorities.

Category-specific clarification questions are used when additional information is required.

Deterministic budget filtering is performed before LLM-based product validation to improve numerical consistency and avoid unnecessary processing.

### 3. Adaptive Product Retrieval

Integrates SerpAPI Google Shopping to retrieve up to 10 product listings per search.

When insufficient eligible products are found, the workflow automatically generates alternative search queries while preserving the original user requirements.

The adaptive retrieval mechanism includes:

- Specification-oriented query rewriting.
- Product-family-oriented query rewriting.
- Jaccard similarity-based duplicate query detection.
- Deterministic fallback queries.
- Aggregation of unique product listings.
- A maximum of two adaptive retries.

Jaccard similarity is calculated using normalized query tokens.

```text
J(A, B) = |A intersection B| / |A union B|
```

A similarity threshold of 0.80 is used to identify nearly identical LLM-generated search queries.

This mechanism improves retrieval diversity while preventing unnecessary search loops and excessive API usage.

### 4. Product Validation and Price Guardrails

Combines deterministic validation with LLM-based semantic relevance assessment.

The validation layer performs:

- Strict maximum budget enforcement.
- Product category verification.
- Irrelevant product and accessory filtering.
- Category-specific minimum plausible price checks.
- Potential partial-payment listing detection.
- Mandatory requirement validation.
- Missing specification identification.

Products exceeding the user's maximum budget are excluded regardless of their recommendation scores.

Price plausibility thresholds are configurable heuristics rather than independently verified market prices.

### 5. Hybrid Recommendation Scoring

The recommendation engine combines deterministic requirement matching with LLM-based semantic relevance.

```text
Hybrid Match Score =
    0.70 × Requirement Match
  + 0.30 × Semantic Relevance
```

The final recommendation score is calculated deterministically in Python using five normalized scoring components:

- Hybrid Match Score
- Product Rating
- Review Count
- Price Value
- Pricing Trust

This separation allows the LLM to handle natural-language reasoning while Python ensures consistent numerical calculations and ranking.

### 6. Dynamic Preference-Aware Ranking

The recommendation engine dynamically adjusts scoring weights according to the user's shopping priorities.

| Scoring Component | Balanced | Budget Focused | Performance Focused | Quality Focused |
|---|---:|---:|---:|---:|
| Hybrid Match | 40% | 30% | 60% | 35% |
| Product Rating | 15% | 10% | 10% | 25% |
| Review Count | 10% | 5% | 5% | 10% |
| Price Value | 20% | 40% | 15% | 10% |
| Pricing Trust | 15% | 15% | 10% | 20% |
| Total | 100% | 100% | 100% | 100% |

The final recommendation score is calculated as:

```text
Final Score =
    (W1 × Hybrid Match)
  + (W2 × Rating Score)
  + (W3 × Review Score)
  + (W4 × Price Value)
  + (W5 × Pricing Trust)
```

Where the scoring weights depend on the selected recommendation profile.

#### Rating Score

```text
Rating Score = (Product Rating / 5) × 100
```

#### Review Score

Logarithmic normalization prevents products with extremely large review counts from dominating the recommendation ranking.

```text
Review Score = min(100, 25 × log10(Reviews + 1))
```

#### Price Value Score

Evaluates the current product price relative to comparable product listings.

```text
Price Value = clamp(
    150 - 100 × Current Price / Peer Median,
    0,
    100
)
```

A neutral score of 50 is assigned when comparable pricing information is unavailable.

### 7. Evidence-Aware Pricing Intelligence

The pricing intelligence module evaluates potentially misleading prices using statistical analysis and available product evidence.

The system incorporates:

- Jaccard similarity-based product peer grouping.
- Median-based price comparison.
- Median Absolute Deviation (MAD).
- Modified Z-score-based anomaly detection.
- Excessive claimed discount detection.
- Suspicious original-price ratios.
- Product rating and review-based risk indicators.

The Modified Z-score helps identify unusual prices while reducing sensitivity to extreme values.

Pricing trust is adjusted according to the amount of available evidence.

```text
Adjusted Trust = 50 + C × (50 - Risk)
```

Where:

- C represents evidence confidence between 0 and 1.
- Risk represents the calculated pricing risk score.
- Adjusted Trust is bounded between 0 and 100.

When comparable pricing evidence is unavailable, pricing trust cannot exceed the neutral score of 50.

Pricing risk and evidence confidence are heuristic advisory indicators, not calibrated probabilities or proof of seller reliability.

### 8. Conversational Product Intelligence

Maintains previously retrieved products in session memory to support contextual conversations and multi-turn product comparisons.

Users can ask follow-up questions without repeating their original requirements.

For example:

- Which of these products is cheaper?
- Compare the top recommendation and first alternative.
- Which smartphone has better battery life?
- Compare their processors and storage.
- Why is this product ranked higher?

The workflow identifies contextual product references and uses available product information to generate relevant responses.

### 9. External Evidence Retrieval and Caching

When required technical specifications are missing from retrieved shopping listings, the system performs additional Google Search requests.

The retrieved specification evidence is used to support product comparisons and contextual answers.

The system also caches specification evidence to:

- Avoid repeated external searches.
- Reduce unnecessary API calls.
- Improve follow-up response latency.
- Maintain consistency across repeated comparisons.

Source links are provided when available.

Unverified specifications are explicitly identified instead of being presented as confirmed information.

### 10. Explainable Product Recommendations

The application provides one top recommendation and up to three alternatives.

Each recommendation includes available information such as:

- Product name and price.
- Seller information.
- Product rating and review count.
- Overall recommendation score.
- Component-level scoring breakdown.
- Pricing risk and evidence confidence.
- Requirement matching information.
- Missing specification warnings.
- Natural-language recommendation explanations.

Dynamic scoring weight visualization helps users understand how their preferences influence the final ranking.

Duplicate product filtering improves recommendation diversity.

### 11. LLM Observability and Performance Monitoring

A custom usage tracking system monitors LLM interactions, external API usage and workflow execution.

The observability dashboard records:

| Metric | Description |
|---|---|
| Input Tokens | Tokens provided to the LLM |
| Output Tokens | Tokens generated by the LLM |
| Total Tokens | Combined input and output tokens |
| LLM Calls | Total model invocation count |
| Successful Calls | Successfully completed model requests |
| Failed Calls | Failed model requests |
| Search Attempts | Number of SerpAPI requests |
| Node Latency | Execution time of individual workflow nodes |
| End-to-End Latency | Total response generation time |
| Estimated LLM Cost | Estimated inference cost based on configured pricing |
| Session Statistics | Aggregated usage across the current session |

This monitoring layer helps identify performance bottlenecks, understand resource consumption and evaluate the efficiency of the agentic workflow.

## Application Screenshots

### Conversational Interface

![BuySmart Agent Home](screenshots/01-home.png)

### Intelligent Product Recommendations

![Product Recommendations](screenshots/02-recommendations.png)

### LLM Observability and Performance Monitoring

![Performance Dashboard](screenshots/03-observability.png)

## Performance Evaluation

The following results were observed during local prototype testing.

### Product Search Benchmark

Test query:

> Suggest a smartphone under ₹20,000.

| Evaluation Metric | Observed Result |
|---|---:|
| End-to-End Response Time | 10.89 seconds |
| Input Tokens | 3,704 |
| Output Tokens | 2,018 |
| Total Tokens | 5,722 |
| LLM Calls | 4 |
| SerpAPI Search Attempts | 1 |
| Estimated LLM Inference Cost | $0.002655 |
| Processed Product Listings | 10 |
| Budget-Compliant Listings | 9 |
| Validated Listings | 9 |
| Distinct Product Titles | 8 |

### Retrieval Enhancement

| Evaluation Metric | Observed Result |
|---|---:|
| Initial Candidate Processing Limit | 5 listings |
| Enhanced Candidate Processing Limit | 10 listings |
| Increase in Candidate Processing Capacity | 100% |
| Maximum Adaptive Retries | 2 |
| Maximum Search Attempts per Product Search | 3 |

The enhanced retrieval workflow demonstrated processing of 10 product candidates using a single SerpAPI request.

Adaptive query rewriting was introduced to improve retrieval diversity when initial search results were insufficient.

### Specification Evidence Caching

| Evaluation Metric | Without Cached Evidence | With Cached Evidence |
|---|---:|---:|
| External Specification Search Attempts | 2 | 0 |
| Follow-up Node Latency | 9.38 seconds | 3.67 seconds |

The repeated product comparison test demonstrated:

- Approximately 60.9% reduction in follow-up node latency.
- Elimination of additional specification search requests when cached evidence was available.

### Price Guardrail Testing

| Evaluation Metric | Observed Result |
|---|---|
| Deterministic Price Plausibility Tests | 11/11 Passed |
| Implausibly Low-Priced Gaming Laptops | Rejected |
| Unrealistic ₹5,000 New Gaming Laptop Request | No Eligible Products Returned |

These results are based on individual controlled prototype tests and do not represent production-level accuracy or average performance guarantees.

Estimated LLM inference costs are calculated using configured model pricing rates and do not represent actual billing or total application operating costs.

## Project Structure

```text
BuySmart-Agent/
│
├── app.py
├── README.md
├── requirements.txt
├── setup.py
├── .env.example
├── .gitignore
├── test_price_guardrail.py
│
├── screenshots/
│   ├── 01-home.png
│   ├── 02-recommendations.png
│   └── 03-observability.png
│
├── src/
│   └── shopping_agent/
│       ├── config.py
│       │
│       ├── graph/
│       │   ├── builder.py
│       │   ├── edges.py
│       │   └── state.py
│       │
│       ├── nodes/
│       │   ├── classify_message_type.py
│       │   ├── classify_intent.py
│       │   ├── answer_followup.py
│       │   ├── parse_query.py
│       │   ├── search_products.py
│       │   ├── validate_deals.py
│       │   ├── rewrite_query.py
│       │   ├── price_validity.py
│       │   └── synthesize.py
│       │
│       ├── services/
│       │   ├── groq_client.py
│       │   └── serpapi_client.py
│       │
│       └── utils/
│           ├── exceptions.py
│           ├── logger.py
│           ├── spec_options.py
│           └── usage_tracker.py
│
└── ui/
    ├── components.py
    └── styles.py
```

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Groq API Key
- SerpAPI API Key

### 1. Clone the Repository

Clone the repository using the GitHub repository URL and navigate to the project directory.

```bash
cd BuySmart-Agent
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
GROQ_API_KEY=YOUR_GROQ_API_KEY
SERPAPI_API_KEY=YOUR_SERPAPI_API_KEY
```

API keys can be obtained from:

- [Groq Console](https://console.groq.com/)
- [SerpAPI](https://serpapi.com/)

Ensure that the `.env` file is excluded from version control.

### 5. Run the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

[http://localhost:8501](http://localhost:8501)

## Example Queries

### Product Discovery

- Suggest a smartphone under ₹20,000.
- Recommend a gaming laptop under ₹60,000.
- Find a smartphone under ₹15,000 with good battery life.
- Suggest an affordable laptop for programming.
- Recommend a performance-focused smartphone within my budget.

### Contextual Follow-up Questions

- Which of these products is cheaper?
- Compare the top recommendation and first alternative.
- Which smartphone has better battery life?
- Compare their processors and storage.
- Why is this product recommended over the others?

### Casual Conversation

- Hello, what can you do?
- How can you help me with shopping?
- Thank you.

## Testing

Run the deterministic price guardrail tests:

```bash
python test_price_guardrail.py
```

Functional testing also covers:

- Budget constraint enforcement.
- Product category and relevance validation.
- Conditional workflow routing.
- Adaptive search and query diversification.
- Preference-aware recommendation scoring.
- Conversational product memory.
- External specification evidence retrieval.
- Specification evidence caching.
- Duplicate product filtering.
- Token consumption and latency monitoring.

## Design Philosophy

BuySmart Agent combines LLM-based intelligence with deterministic engineering logic to create a controlled, transparent and explainable agentic AI application.

### LLM-Based Responsibilities

- Natural-language understanding.
- Product requirement extraction.
- Conversation and intent classification.
- Semantic relevance assessment.
- Adaptive search query rewriting.
- Contextual question answering.
- Natural-language recommendation explanations.

### Deterministic Python Responsibilities

- Budget constraint enforcement.
- Price plausibility validation.
- Query similarity calculations.
- Search retry limit enforcement.
- Statistical pricing risk analysis.
- Recommendation score calculations.
- Product ranking and duplicate filtering.
- Usage tracking and performance monitoring.

This hybrid architecture reduces dependence on LLM-generated numerical decisions while maintaining flexibility in natural-language understanding and reasoning.

## Applications

- Personalized e-commerce product discovery.
- Budget-aware shopping assistance.
- Intelligent product comparison.
- Consumer pricing intelligence.
- Explainable recommendation systems.
- Conversational commerce.
- Agentic AI workflow development.
- LLM performance and cost monitoring.

## Developer

**Rohit Singh**

B.Tech — Electrical and Electronics Engineering

National Institute of Technology Karnataka (NITK), Surathkal
