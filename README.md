# 🛒 BuySmart Agent — Intelligent Agentic AI Shopping Assistant

[![Streamlit Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://buysmart-agent.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20AI-green)
![Groq](https://img.shields.io/badge/Groq-GPT--OSS--120B-orange)
![SerpAPI](https://img.shields.io/badge/SerpAPI-Product%20Search-blue)

## Project Overview

BuySmart Agent is an intelligent Agentic AI shopping assistant that helps users discover, evaluate and compare products based on their budget, technical requirements and personal preferences.

The system integrates LangGraph-based workflow orchestration, live product retrieval, adaptive query rewriting, deterministic recommendation scoring, statistical pricing analysis and conversational memory.

It combines LLM-based reasoning with deterministic Python logic to deliver personalized, transparent and evidence-aware product recommendations.

## 🚀 Live Demo

[Try BuySmart Agent](https://buysmart-agent.streamlit.app/)

---

## 🎯 Why This Project?

Traditional online shopping platforms provide numerous product listings, leaving users responsible for comparing specifications, evaluating prices and identifying suitable products.

BuySmart Agent addresses these challenges by:

- Understanding natural-language shopping requirements.
- Finding relevant products within a specified budget.
- Identifying potentially misleading prices and discounts.
- Ranking products according to individual preferences.
- Explaining why a particular product is recommended.
- Supporting contextual product comparisons and follow-up questions.

The objective is to help users make informed purchasing decisions rather than simply recommending the cheapest available product.

## ✨ Key Features

- **Agentic Workflow:** Stateful LangGraph orchestration with 10 workflow nodes, conditional routing and iterative execution.

- **Intelligent Requirement Extraction:** Extracts product categories, budget, specifications and preferences from natural-language queries.

- **Live Product Search:** Retrieves up to 10 product listings per search using SerpAPI Google Shopping.

- **Adaptive Retrieval:** Automatically rewrites search queries when insufficient eligible products are found, with a maximum of two retries.

- **Strict Budget Enforcement:** Filters over-budget products, irrelevant listings, accessories and implausibly priced products.

- **Dynamic Recommendation Scoring:** Adjusts ranking weights according to budget, performance, quality and balanced shopping preferences.

- **Pricing Intelligence:** Uses statistical price comparison and evidence-adjusted trust scores to identify potentially misleading listings.

- **Conversational Memory:** Maintains product context and supports multi-turn conversations and contextual comparisons.

- **Specification Evidence Retrieval:** Retrieves missing technical specifications through Google Search and caches evidence for subsequent questions.

- **Explainable Recommendations:** Displays recommendation scores, component-level calculations, pricing warnings and alternative products.

- **LLM Observability:** Monitors token consumption, API calls, execution latency and estimated inference costs.

- **Interactive Dashboard:** Streamlit-based conversational interface with recommendation cards and performance monitoring.

---

## 🔄 System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Classify Message Type]

    B -->|Casual Conversation| Z[Return Response]
    B -->|Shopping Request| C[Classify Intent]

    C -->|Follow-up| D[Answer Follow-up]
    D --> E[Product Memory and Specification Evidence]
    E --> Z

    C -->|New Search| F[Parse Query]
    F --> G[Initialize Search]
    G --> H[Search Products using SerpAPI]

    H --> I[Validate Products]
    I --> J{Sufficient Products or Retry Limit?}

    J -->|No| K[Rewrite Search Query]
    K --> H

    J -->|Yes or Search Error| L[Pricing Risk Analysis]
    L --> M[Recommendation Scoring and Ranking]
    M --> N[Streamlit Interface]
    N --> Z
```

The architecture combines sequential, conditional and iterative workflows. Shared graph state maintains user requirements, retrieved products, search history and conversational context throughout execution.

Clarification handling is managed through the application interface.

## 🧠 LangGraph Workflow

The system consists of 10 registered workflow nodes.

| Node | Responsibility |
|---|---|
| `classify_message_type` | Distinguishes shopping requests from casual conversation |
| `classify_intent` | Identifies new searches and follow-up questions |
| `answer_followup` | Answers questions using product memory and external evidence |
| `parse_query` | Extracts product requirements, budget and preferences |
| `initialize_search` | Initializes search-specific state |
| `search_products` | Retrieves and aggregates product listings |
| `validate_deals` | Validates budget, category and product requirements |
| `rewrite_query` | Generates alternative search queries |
| `price_validity` | Evaluates pricing risk and evidence confidence |
| `synthesize` | Calculates scores, ranks products and generates explanations |

---

## ⚙️ Technical Highlights

### 1. Dynamic Requirement Extraction

The system converts natural-language shopping requests into structured product requirements.

It distinguishes between mandatory constraints and soft preferences, allowing users to specify:

- Product category
- Maximum budget
- Intended use case
- Technical specifications
- Performance and quality preferences

Category-specific clarification questions are presented when additional information is required.

### 2. Adaptive Product Retrieval

When the initial search returns insufficient eligible products, the agent rewrites the search query and retrieves additional candidates.

The retrieval mechanism includes:

- Specification-oriented query rewriting.
- Product-family-oriented query rewriting.
- Jaccard similarity-based duplicate query detection.
- Deterministic fallback queries.
- Product aggregation and deduplication.
- A maximum of two adaptive retries.

Jaccard similarity is used to prevent repetitive search queries.

```text
J(A, B) = |A ∩ B| / |A ∪ B|
```

A similarity threshold of 0.80 identifies nearly identical generated queries.

The workflow improves retrieval diversity while preserving the user's original requirements and budget constraints.

### 3. Product Validation and Price Guardrails

The validation layer combines deterministic filtering with LLM-based semantic relevance assessment.

Products are evaluated using:

- Maximum budget constraints.
- Product category and relevance.
- Mandatory requirements.
- Category-specific price plausibility thresholds.
- Potential partial-payment listings.
- Missing or unverifiable specifications.

Products exceeding the maximum budget are excluded regardless of their recommendation scores.

Price plausibility thresholds are configurable heuristics rather than verified market prices.

### 4. Hybrid Recommendation Scoring

The recommendation engine combines deterministic requirement matching with LLM-based semantic relevance.

```text
Hybrid Match = 0.70 × Requirement Match
             + 0.30 × Semantic Relevance
```

The final recommendation score is calculated in Python using five normalized components:

- Hybrid Match
- Product Rating
- Review Count
- Price Value
- Pricing Trust

### 5. Dynamic Preference-Aware Ranking

The system adjusts recommendation weights according to the user's shopping priorities.

| Component | Balanced | Budget | Performance | Quality |
|---|---:|---:|---:|---:|
| Hybrid Match | 40% | 30% | 60% | 35% |
| Product Rating | 15% | 10% | 10% | 25% |
| Review Count | 10% | 5% | 5% | 10% |
| Price Value | 20% | 40% | 15% | 10% |
| Pricing Trust | 15% | 15% | 10% | 20% |
| **Total** | **100%** | **100%** | **100%** | **100%** |

The final recommendation score is the weighted sum of these components.

```text
Final Score = Σ (Component Score × Assigned Weight)
```

Product ratings are normalized to a 0–100 scale, review counts use logarithmic normalization, and price value is calculated relative to comparable product prices.

The system presents one top recommendation and up to three alternatives.

### 6. Evidence-Aware Pricing Intelligence

The pricing engine evaluates unusual product prices using statistical analysis and available product evidence.

It incorporates:

- Jaccard similarity-based product peer grouping.
- Median-based price comparison.
- Median Absolute Deviation (MAD).
- Modified Z-score-based anomaly detection.
- Excessive claimed discounts.
- Suspicious original-price ratios.
- Product rating and review-based risk indicators.

Pricing trust is adjusted according to available evidence.

```text
Adjusted Trust = 50 + C × (50 - Risk)
```

Where:

- `C` represents evidence confidence between 0 and 1.
- `Risk` represents the calculated pricing risk score.
- Adjusted Trust is bounded between 0 and 100.

When comparable pricing evidence is unavailable, pricing trust cannot exceed the neutral score of 50.

Pricing risk is an advisory indicator, not proof of fraud or seller reliability.

### 7. Conversational Product Memory

The application maintains previously retrieved products and conversation context within the current session.

This enables users to ask follow-up questions without repeating their original requirements.

When technical specifications are unavailable, the system retrieves additional evidence through Google Search and provides source links when available.

Specification evidence is cached to reduce repeated external searches and improve follow-up response latency.

### 8. Explainable Recommendations

Each recommendation provides available information such as:

- Product name, price and seller.
- Product ratings and reviews.
- Overall recommendation score.
- Component-level scoring breakdown.
- Dynamic scoring weights.
- Pricing risk and evidence confidence.
- Requirement matching information.
- Missing specification warnings.
- Natural-language explanations.

The numerical ranking is calculated deterministically in Python, while the LLM explains the recommendations using available product evidence.

### 9. LLM Observability

A custom usage tracking system monitors application execution and resource consumption.

The observability dashboard tracks:

- Input, output and total tokens.
- Successful and failed LLM calls.
- SerpAPI search attempts.
- Individual workflow node latency.
- End-to-end response latency.
- Estimated LLM inference cost.
- Session-level usage statistics.

This provides visibility into workflow efficiency, resource utilization and performance bottlenecks.

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Agentic AI Framework | LangGraph |
| LLM Framework | LangChain Core |
| Large Language Model | GPT-OSS 120B |
| LLM Inference | Groq |
| Product Retrieval | SerpAPI Google Shopping |
| Specification Retrieval | SerpAPI Google Search |
| Structured Output | Pydantic |
| Statistical Analysis | Jaccard Similarity, Median, MAD, Modified Z-score |
| Conversational Memory | Graph State, Session State |
| User Interface | Streamlit |
| Deployment | Streamlit Community Cloud |
| Testing | Python Assertions / Pytest |

---

## 📊 Performance Evaluation

The following results were observed during local prototype testing.

### Product Search Benchmark

Test query: **Suggest a smartphone under ₹20,000.**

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

### Retrieval and Workflow Optimization

| Evaluation Metric | Observed Result |
|---|---:|
| Initial Candidate Processing Limit | 5 |
| Enhanced Candidate Processing Limit | 10 |
| Increase in Candidate Processing Capacity | 100% |
| Maximum Adaptive Retries | 2 |
| Registered LangGraph Nodes | 10 |
| Dynamic Scoring Profiles | 4 |
| Price Guardrail Tests | 11/11 Passed |

### Specification Evidence Caching

| Metric | Without Cache | With Cache |
|---|---:|---:|
| External Specification Searches | 2 | 0 |
| Follow-up Node Latency | 9.38 seconds | 3.67 seconds |

The repeated comparison test demonstrated approximately **60.9% reduction in follow-up node latency** and eliminated additional specification search requests through cached evidence.

The price guardrail tests also successfully rejected implausibly low-priced gaming laptop listings and returned no eligible products for an unrealistic ₹5,000 new gaming laptop request.

Results are based on individual prototype tests and do not represent production-level accuracy or average performance guarantees. Estimated inference costs are based on configured model pricing rather than actual billing.

---

## 📸 Application Screenshots

### Conversational Interface

![BuySmart Agent Home](screenshots/01-home.png)

### Intelligent Product Recommendations

![Product Recommendations](screenshots/02-recommendations.png)

### LLM Observability Dashboard

![Performance Dashboard](screenshots/03-observability.png)

---

## 🏗️ Project Structure

```text
BuySmart-Agent/
│
├── app.py
├── README.md
├── requirements.txt
├── setup.py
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

## 💬 Example Queries

### Product Discovery

```text
Suggest a smartphone under ₹20,000.

Recommend a gaming laptop under ₹60,000.

Find a smartphone under ₹15,000 with good battery life.

Suggest an affordable laptop for programming.
```

### Contextual Product Comparison

```text
Which of these products is cheaper?

Compare the top recommendation and first alternative.

Which smartphone has better battery life?

Compare their processors and storage.

Why is this product recommended over the others?
```

### Casual Conversation

```text
Hello, what can you do?

How can you help me with shopping?

Thank you.
```

---

## 🧩 Design Philosophy

### LLM Reasoning + Deterministic Engineering

The application separates language understanding from numerical decision-making.

```text
LLM
├── Understand natural-language queries
├── Classify messages and shopping intent
├── Extract product requirements
├── Evaluate semantic relevance
├── Rewrite unsuccessful search queries
└── Generate contextual explanations

Python
├── Enforce budget constraints
├── Validate product price plausibility
├── Calculate query similarity
├── Control adaptive search retries
├── Calculate statistical pricing risk
├── Calculate recommendation scores
├── Rank and deduplicate products
└── Track usage and execution metrics
```

This hybrid approach improves numerical consistency, transparency and control while maintaining the flexibility of LLM-based reasoning.

## 🧪 Testing

Deterministic price guardrail tests can be executed using:

```bash
python test_price_guardrail.py
```

Functional testing covers budget enforcement, adaptive retrieval, preference-aware ranking, conversational memory, specification caching, duplicate filtering and observability.

## 📌 Applications

- Personalized shopping assistance
- Intelligent e-commerce product discovery
- Budget-aware recommendation systems
- Conversational product comparison
- Consumer pricing intelligence
- Explainable AI recommendation systems

---

## 👨‍💻 Developer

**Rohit Singh**

B.Tech — Electrical and Electronics Engineering

National Institute of Technology Karnataka (NITK), Surathkal
