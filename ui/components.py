import html as _html
import re
from urllib.parse import quote_plus, urlparse

import streamlit as st

from src.shopping_agent.nodes.synthesize import get_score_breakdown

# Score-badge thresholds, named instead of repeated magic numbers (80/60)
SCORE_HIGH_THRESHOLD = 80
SCORE_MID_THRESHOLD = 60

RISK_LEVEL_STYLE = {
    "INSUFFICIENT EVIDENCE": (
        "Insufficient Evidence",
        "var(--accent-gold)",
    ),
    "UNKNOWN": (
        "Not Assessed",
        "var(--text-secondary)",
    ),
    "LOW": ("Low Risk", "var(--success)"),
    "MEDIUM": ("Moderate Risk", "var(--accent-gold)"),
    "HIGH": ("High Risk", "var(--danger)"),
    "VERY HIGH": ("Very High Risk", "var(--danger)"),
}


# ============================================================================
# Small shared helpers
# ============================================================================

def _esc(value) -> str:
    """Escape a value for safe HTML embedding. None becomes an empty string."""
    if value is None:
        return ""
    return _html.escape(str(value), quote=True)


def _score_class(score, prefix: str) -> str:
    """Shared logic behind every colour-coded score pill."""
    try:
        value = float(score)
    except (TypeError, ValueError):
        return f"{prefix}-mid"

    value = max(0.0, min(100.0, value))

    if value >= SCORE_HIGH_THRESHOLD:
        return f"{prefix}-high"
    if value >= SCORE_MID_THRESHOLD:
        return f"{prefix}-mid"
    return f"{prefix}-low"


def _score_pill(score) -> str:
    """Small colour-coded '73/100' pill used throughout the card."""
    if score is None:
        return '<span class="score-pill score-pill-mid">N/A</span>'
    cls = _score_class(score, "score-pill")
    try:
        display = f"{round(float(score))}/100"
    except (TypeError, ValueError):
        display = "N/A"
    return f'<span class="{cls}">{display}</span>'


def _parse_reviews(value):
    """Parse review counts such as 1234, '1,234', or '1,234 reviews'."""
    if value is None:
        return None
    match = re.search(r"\d[\d,]*", str(value))
    if not match:
        return None
    try:
        return int(match.group(0).replace(",", ""))
    except ValueError:
        return None


def render_star_rating(rating, reviews=None) -> str:
    """Render a real buyer rating without inventing missing data."""
    if rating is None or str(rating).strip() == "":
        return ""

    try:
        rating_value = float(rating)
    except (TypeError, ValueError):
        return ""

    if not (0.0 <= rating_value <= 5.0):
        return ""

    full_stars = int(rating_value)
    half_star = 1 if rating_value - full_stars >= 0.5 else 0
    empty_stars = max(0, 5 - full_stars - half_star)

    stars_html = "★" * full_stars
    if half_star:
        stars_html += "⯨"
    stars_html += "☆" * empty_stars

    review_count = _parse_reviews(reviews)
    review_text = f" ({review_count:,} reviews)" if review_count is not None else ""

    return (
        f'<span class="star-rating">{stars_html}</span>'
        f'<span class="star-rating-count">{rating_value:.1f}/5{_esc(review_text)}</span>'
    )


def get_product_link(product: dict) -> str:
    """Return a safe product URL, with a Google Shopping fallback."""
    link = product.get("link")

    if link:
        candidate = str(link).strip()
        try:
            parsed = urlparse(candidate)
            if parsed.scheme in {"http", "https"} and parsed.netloc:
                return candidate
        except ValueError:
            pass

    title = str(product.get("title") or "product").strip()
    return f"https://www.google.com/search?q={quote_plus(title)}&tbm=shop"


def _find_full_product(product_id, last_shown_deals: list) -> dict:
    """
    structured_recommendation only carries a curated subset of fields.
    For a few sections (score breakdown, full pricing-risk reasons) we
    need the full product dict, which only lives in last_shown_deals
    (state's "full product dicts from the MOST RECENT search"). Falls
    back to {} gracefully if the id can't be found (e.g. an older chat
    message being re-rendered after a newer search replaced
    last_shown_deals).
    """
    if not product_id or not last_shown_deals:
        return {}
    return next((p for p in last_shown_deals if p.get("id") == product_id), {}) or {}


def _score_calculation_open_key(product_id: str) -> str:
    """Stable session-state key for the calculation card belonging to a product."""
    return f"ssa_score_calc_open_{product_id}"


def _render_score_calculation_button(product: dict, render_key: str = ""):
    """Show an opt-in button; detailed calculations stay hidden by default."""
    product_id = str(product.get("id") or "").strip()
    if not product_id:
        st.button(
            "🧮 See calculation",
            key=f"score_calc_missing_{render_key}_{product.get('title', 'product')}",
            disabled=True,
            use_container_width=True,
            help="A product ID is required to retrieve its exact score breakdown.",
        )
        return

    if st.button(
        "🧮 See calculation",
        key=f"ssa_score_calc_button_{product_id}",
        use_container_width=True,
        help="Open the detailed recommendation-score calculation for this product.",
    ):
        st.session_state[_score_calculation_open_key(product_id)] = True


def _render_score_calculation_card_if_open(
    product: dict,
    last_shown_deals: list,
):
    """Render a closable, on-demand card showing the exact scoring procedure."""
    product_id = str(product.get("id") or "").strip()
    if not product_id:
        return

    open_key = _score_calculation_open_key(product_id)
    if not st.session_state.get(open_key, False):
        return

    with st.container(border=True):
        title_col, close_col = st.columns([0.9, 0.1])
        with title_col:
            st.markdown("### 🧮 How this recommendation score was calculated")
        with close_col:
            if st.button(
                "✕",
                key=f"ssa_score_calc_close_{product_id}",
                help="Close this calculation card",
            ):
                st.session_state[open_key] = False
                st.rerun()

        st.caption(str(product.get("title") or "Selected product"))
        breakdown = get_score_breakdown(product_id, last_shown_deals)
        if not breakdown:
            st.warning(
                "The full product data for this calculation is unavailable in this chat turn. "
                "Run a new search to see its detailed score breakdown."
            )
            return

        hybrid = breakdown.get("hybrid_formula") or {}
        inputs = breakdown.get("raw_inputs") or {}
        rows = breakdown.get("formula_rows") or []
        exact_scores = breakdown.get("exact_scores") or {}

        # DYNAMIC SCORE UI V1
        profile = breakdown.get(
            "preference_profile", "balanced"
        )

        weights = {
            row["key"]: float(row["weight_pct"]) / 100
            for row in rows
        }

        match_weight = weights.get("match", 0)

        st.caption(
            f"Scoring profile: {profile.title()}"
        )

        st.markdown(
            f"**1. Hybrid match score** — "
            f"this contributes {match_weight:.0%} "
            f"to the final score."
        )
        requirement_score = hybrid.get("requirement_score")
        semantic_score = float(hybrid.get("semantic_score") or 0.0)
        hybrid_score = float(hybrid.get("hybrid_score") or 0.0)

        if hybrid.get("fallback_to_semantic") or requirement_score is None:
            st.info(
                "No structured requirement-match score was available. "
                "The code therefore uses the semantic-relevance score as the entire hybrid score."
            )
            st.code(f"Hybrid Match = Semantic Relevance = {semantic_score:.2f}")
        else:
            requirement_score = float(requirement_score)
            requirement_pct = float(hybrid.get("requirement_weight_pct", 70)) / 100.0
            semantic_pct = float(hybrid.get("semantic_weight_pct", 30)) / 100.0
            st.code(
                f"Hybrid Match = (Requirement Match × {requirement_pct:.2f}) "
                f"+ (Semantic Relevance × {semantic_pct:.2f})\n"
                f"              = ({requirement_score:.2f} × {requirement_pct:.2f}) "
                f"+ ({semantic_score:.2f} × {semantic_pct:.2f})\n"
                f"              = {hybrid_score:.2f}/100"
            )
            st.caption(
                f"Effective contribution to the final score: "
                f"Requirement Match {match_weight * requirement_pct:.0%}; "
                f"Semantic Relevance {match_weight * semantic_pct:.0%}. "
                f"Together, they make up the "
                f"{match_weight:.0%} Hybrid Match component."
            )

        st.markdown("**2. Scores used in the final recommendation**")
        rating = float(inputs.get("rating") or 0.0)
        review_count = int(inputs.get("review_count") or 0)
        current_price = float(inputs.get("current_price") or 0.0)
        peer_median = inputs.get("peer_median")
        risk_score = inputs.get("pricing_risk_score")

        pricing_product = _find_full_product(
            product_id,
            last_shown_deals,
        )

        trust_formula = _pricing_formula_text(
            pricing_product
        )

        formula_by_key = {
            "match": f"Hybrid match = {float(exact_scores.get('match', hybrid_score)):.4f}",
            "rating": f"clip(({rating:.2f} ÷ 5) × 100, 0, 100)",
            "reviews": f"min(100, log10({review_count} + 1) ÷ 4 × 100)",
            "price_value": (
                f"clip(150 − ({current_price:,.2f} ÷ {float(peer_median):,.2f} × 100), 0, 100)"
                if inputs.get("price_value_uses_peer_median") and peer_median
                else "Neutral default = 50 (valid price/peer median unavailable)"
            ),
            "pricing_trust": trust_formula,
        }

        table_rows = []
        contribution_values = []
        for row in rows:
            key = row.get("key")
            score_exact = float(row.get("score_exact", row.get("score", 0.0)))
            weight_pct = int(row.get("weight_pct", 0))
            contribution = float(
                row.get("contribution_exact", row.get("contribution", score_exact * weight_pct / 100.0))
            )
            contribution_values.append(contribution)
            table_rows.append(
                {
                    "Component": row.get("label", key),
                    "Score (/100)": f"{score_exact:.4f}",
                    "Calculation": formula_by_key.get(key, "—"),
                    "Weight": f"{weight_pct}%",
                    "Contribution": f"{score_exact:.4f} × {weight_pct / 100:.2f} = {contribution:.4f}",
                }
            )

        if table_rows:
            st.table(table_rows)

        st.markdown("**3. Final recommendation score**")
        contribution_equation = " + ".join(f"{value:.4f}" for value in contribution_values)
        unrounded_total = float(
            breakdown.get("computed_total_unrounded", breakdown.get("computed_total") or 0.0)
        )
        final_score = float(
            breakdown.get("overall")
            if breakdown.get("overall") is not None
            else breakdown.get("computed_total", 0.0)
        )
        st.code(
            "Final Score = " + " + ".join(
                f"({row.get('label', row.get('key'))} × "
                f"{float(row.get('weight_pct', 0)) / 100:.2f})"
                for row in rows
            ) + "\n"
            f"              = {contribution_equation}\n"
            f"              = {unrounded_total:.4f}\n"
            f"Final Recommendation Score = round({unrounded_total:.4f}, 2) = {final_score:.2f}/100"
        )


# ============================================================================
# TOP PICK
# ============================================================================

def _render_score_panel(top: dict, last_shown_deals: list):
    overall = top.get("recommendation_score")
    overall_cls = _score_class(overall, "scorepanel-overall")
    color_map = {
        "scorepanel-overall-high": "var(--success)",
        "scorepanel-overall-mid": "var(--accent-gold)",
        "scorepanel-overall-low": "var(--danger)",
    }
    overall_color = color_map.get(overall_cls, "var(--accent-gold)")
    overall_display = f"{round(float(overall))}" if overall is not None else "N/A"

    breakdown = get_score_breakdown(top.get("id"), last_shown_deals)

    rows_html = ""
    if breakdown:
        profile = breakdown.get(
            "preference_profile", "balanced"
        )

        profile_label = {
            "balanced": "Balanced",
            "budget": "Budget Focused",
            "performance": "Performance Focused",
            "quality": "Quality Focused",
        }.get(profile, profile.title())

        rows_html += (
            f'<div class="score-row">'
            f'<span class="score-row-label">'
            f'Scoring Profile</span>'
            f'<b>{_esc(profile_label)}</b>'
            f'</div>'
        )

        labels = {
            "match": "Match",
            "rating": "Rating",
            "reviews": "Reviews",
            "price_value": "Price Value",
            "pricing_trust": "Pricing Trust",
        }

        row_defs = [
            (
                f"{labels.get(row['key'], row['key'])} "
                f"({row['weight_pct']}%)",
                row.get("score"),
            )
            for row in breakdown.get("formula_rows", [])
        ]
        for label, val in row_defs:
            rows_html += (
                f'<div class="score-row">'
                f'<span class="score-row-label">{_esc(label)}</span>'
                f'{_score_pill(val)}'
                f'</div>'
            )
    else:
        # Breakdown unavailable (e.g. an older turn whose last_shown_deals
        # was overwritten by a later search) — fall back to just the
        # confidence score, which structured_recommendation always has.
        rows_html = (
            f'<div class="score-row">'
            f'<span class="score-row-label">Semantic Relevance</span>'
            f'{_score_pill(top.get("confidence_score"))}'
            f'</div>'
        )

    st.markdown(f"""
    <div class="toppick-scorepanel">
        <div class="scorepanel-label">Overall Score</div>
        <div class="scorepanel-overall" style="color:{overall_color};">
            {overall_display}<span class="suffix">/100</span>
        </div>
        {rows_html}
    </div>
    """, unsafe_allow_html=True)


def _render_top_pick(top: dict, last_shown_deals: list):
    thumb = top.get("thumbnail")
    img_block = (
        f'<img src="{_esc(thumb)}" alt="{_esc(top.get("title"))}" />'
        if thumb else '<span class="toppick-noimg">📦</span>'
    )

    tags_html = "".join(
        f'<span class="tag-good">✓ {_esc(t)}</span>'
        for t in (top.get("specs_matched") or [])
        if str(t).strip().lower()
        != "detailed specifications unavailable"
    )
    if top.get("specs_warning"):
        tags_html += f'<span class="tag-warn">⚠ {_esc(top["specs_warning"])}</span>'

    price = top.get("price")
    price_display = f"₹{price:,.2f}" if isinstance(price, (int, float)) else (f"₹{_esc(price)}" if price else "Price unavailable")

    rating_html = render_star_rating(top.get("rating"), top.get("reviews"))

    st.html(f"""
    <div class="toppick-card">
        <div class="toppick-badge-row">
            <span class="toppick-badge">⭐ TOP PICK</span>
            <span class="toppick-subtext">Best match for your request</span>
        </div>
        <div class="toppick-grid">
            <div class="toppick-imgwrap">{img_block}</div>
            <div class="toppick-body">
                <p class="toppick-title">{_esc(top.get('title', 'Untitled product'))}</p>
                <div class="tag-row">{tags_html}</div>
                {f'<div style="margin-bottom:8px;">{rating_html}</div>' if rating_html else ''}
                <p class="toppick-price">{price_display}</p>
                <p class="toppick-store">via {_esc(top.get('source') or 'Unknown store')}</p>
                <p class="toppick-desc">{_esc(top.get('why_it_wins', ''))}</p>
            </div>
        </div>
    </div>
    """)


def _render_top_pick_full(top: dict, last_shown_deals: list, render_key: str):
    """Top pick card + score panel side-by-side, then the View Deal CTA."""
    col_main, col_score = st.columns([2.4, 1], gap="medium")
    with col_main:
        _render_top_pick(top, last_shown_deals)
    with col_score:
        _render_score_panel(top, last_shown_deals)

    calc_col, deal_col = st.columns([1, 1], gap="small")
    with calc_col:
        _render_score_calculation_button(top, render_key)
    with deal_col:
        st.link_button(
            "View Deal ↗",
            get_product_link(top),
            key=f"top_link_{render_key}",
            use_container_width=True,
        )
    _render_score_calculation_card_if_open(top, last_shown_deals)


# ============================================================================
# ALTERNATIVES
# ============================================================================

def _render_alternatives(alternatives: list, render_key: str, last_shown_deals: list):
    if not alternatives:
        return

    st.html(
        f'<p class="section-eyebrow">Alternatives ({len(alternatives)})</p>'
    )

    cols = st.columns(len(alternatives)) if len(alternatives) <= 3 else st.columns(3)

    for idx, alt in enumerate(alternatives):
        col = cols[idx % len(cols)]

        with col:
            thumb = alt.get("thumbnail")
            title = str(alt.get("title") or "Untitled product")

            img_block = (
                f'<img src="{_esc(thumb)}" alt="{_esc(title)}" />'
                if thumb
                else '<span class="alt-noimg">📦</span>'
            )

            card_class = (
                "alt-card alt-card-suspicious"
                if alt.get("is_suspicious_pricing")
                else "alt-card"
            )

            price = alt.get("price")

            if isinstance(price, (int, float)) and not isinstance(price, bool):
                price_display = (
                    f"₹{int(price):,}"
                    if float(price).is_integer()
                    else f"₹{float(price):,.2f}"
                )
            else:
                price_display = (
                    f"₹{_esc(price)}"
                    if price is not None and str(price).strip()
                    else "N/A"
                )

            trade_off = str(
                alt.get("trade_off")
                or "A different trade-off compared with the top pick."
            ).strip()

            suspicious = bool(alt.get("is_suspicious_pricing"))

            trade_off_cls = (
                "alt-tradeoff alt-tradeoff-flagged"
                if suspicious
                else "alt-tradeoff"
            )

            trade_off_prefix = "⚠ " if suspicious else ""

            rating_html = render_star_rating(
                alt.get("rating"),
                alt.get("reviews"),
            )

            # IMPORTANT:
            # Use st.html(), NOT st.markdown().
            card_html = f"""
<div class="{card_class}">
    <div class="alt-imgwrap">{img_block}</div>

    <div class="alt-top-row">
        <p class="alt-title">{_esc(title)}</p>
    </div>

    <div class="alt-top-row">
        {_score_pill(alt.get("recommendation_score"))}
        <span class="alt-price">{price_display}</span>
    </div>

    {f'<div>{rating_html}</div>' if rating_html else ''}

    <p class="{trade_off_cls}">
        {trade_off_prefix}{_esc(trade_off)}
    </p>
</div>
"""

            st.html(card_html)

            _render_score_calculation_button(alt, f"{render_key}_{idx}")
            _render_score_calculation_card_if_open(alt, last_shown_deals)

            st.link_button(
                "View Deal ↗",
                get_product_link(alt),
                key=f"alt_link_{render_key}_{idx}",
                use_container_width=True,
            )

# ============================================================================
# WHY THIS IS THE BEST MATCH
# ============================================================================

def _render_why_best_match(top: dict):
    items_html = ""

    if top.get("why_it_wins"):
        items_html += (
            f'<div class="checklist-item"><span class="checklist-icon-good">✓</span>'
            f'<span>{_esc(top["why_it_wins"])}</span></div>'
        )

    for spec in (top.get("specs_matched") or []):

        if str(spec).strip().lower() == (
            "detailed specifications unavailable"
        ):
            continue
        items_html += (
            f'<div class="checklist-item"><span class="checklist-icon-good">✓</span>'
            f'<span>Matches: {_esc(spec)}</span></div>'
        )

    if top.get("specs_warning"):
        items_html += (
            f'<div class="checklist-item"><span class="checklist-icon-warn">⚠</span>'
            f'<span>{_esc(top["specs_warning"])}</span></div>'
        )

    reviews = _parse_reviews(top.get("reviews"))
    if reviews is not None and reviews < 50:
        items_html += (
            '<div class="checklist-item"><span class="checklist-icon-warn">⚠</span>'
            '<span>Limited review count — more data would increase confidence.</span></div>'
        )

    if not items_html:
        items_html = '<div class="checklist-item"><span>No additional match details available for this listing.</span></div>'

    st.markdown(f"""
    <div class="info-card">
        <p class="info-card-title">✅ Why This Is The Best Match</p>
        {items_html}
    </div>
    """, unsafe_allow_html=True)


# ============================================================================
# PRICING TRUST
# ============================================================================


# EVIDENCE PRICING UI V1

def _pricing_formula_text(product):

    risk = product.get("pricing_risk_score")
    confidence = product.get(
        "pricing_evidence_confidence"
    )

    trust = product.get("pricing_trust_score")

    if (
        risk is None
        or confidence is None
        or trust is None
    ):
        return "Neutral default = 50 (assessment unavailable)"

    confidence = float(confidence) / 100
    risk = float(risk)

    formula = (
        f"50 + {confidence:.2f} × "
        f"(50 − {risk:.2f})"
    )

    if not product.get("pricing_peer_available"):
        formula = f"min(50, {formula})"

    return f"{formula} = {float(trust):.2f}"


def _render_pricing_trust(top: dict, last_shown_deals: list):

    full_product = _find_full_product(
        top.get("id"),
        last_shown_deals,
    )

    product = {**top, **full_product}

    risk_score = product.get("pricing_risk_score")

    confidence = product.get(
        "pricing_evidence_confidence"
    )

    trust_score = product.get("pricing_trust_score")

    peer_available = bool(
        product.get("pricing_peer_available")
    )

    risk_level = str(
        product.get("pricing_risk_level") or "UNKNOWN"
    ).strip().upper()

    assessed = (
        risk_score is not None
        and confidence is not None
        and trust_score is not None
    )

    if not assessed:

        trust_score = 50.0
        confidence = 0
        risk_level = "UNKNOWN"

    trust_score = max(
        0, min(100, float(trust_score))
    )

    confidence = max(
        0, min(100, float(confidence))
    )

    risk_label, label_color = RISK_LEVEL_STYLE.get(
        risk_level,
        ("Unknown", "var(--text-secondary)")
    )

    ring_color = label_color
    ring_pct = trust_score

    risk_display = (
        f"{float(risk_score):.0f}/100"
        if assessed
        else "Unavailable"
    )

    reasons = product.get(
        "pricing_risk_reasons", []
    ) or []

    evidence = product.get(
        "pricing_evidence_reasons", []
    ) or []

    reasons_html = ""

    for reason in reasons:

        reasons_html += (
            '<div class="keyspec-row">'
            '<span>⚠</span>'
            f'<span>{_esc(reason)}</span>'
            '</div>'
        )

    if not reasons and assessed:

        reasons_html += (
            '<div class="keyspec-row">'
            '<span>•</span>'
            '<span>No risk signals detected in '
            'the available data.</span>'
            '</div>'
        )

    evidence_html = "".join(
        '<div class="keyspec-row">'
        '<span>•</span>'
        f'<span>{_esc(item)}</span>'
        '</div>'
        for item in evidence
    )

    if not assessed:

        limitation = (
            "Pricing assessment unavailable. "
            "A neutral ranking score is used."
        )

    elif not peer_available:

        limitation = (
            "Comparable pricing is unavailable. "
            "Trust is capped at 50."
        )

    else:

        limitation = (
            "This assessment uses retrieved listings, "
            "not independently verified market prices."
        )

    st.html(f"""
    <div class="info-card">

        <p class="info-card-title">
            🛡️ Pricing Trust (Evidence Adjusted)
        </p>

        <div class="trust-ring-wrap">

            <div class="trust-ring"
                 style="background: conic-gradient(
                     {ring_color} calc({ring_pct} * 1%),
                     var(--border-subtle) 0
                 );">

                <div class="trust-ring-inner">

                    <span class="trust-ring-value">
                        {round(trust_score)}
                    </span>

                    <span class="trust-ring-max">
                        /100
                    </span>

                </div>

            </div>

            <div>

                <div class="trust-risk-label"
                     style="color:{label_color};">

                    {_esc(risk_label)}

                </div>

                <p style="font-size:12px;">
                    Detected risk: {_esc(risk_display)}
                </p>

                <p style="font-size:12px;">
                    Evidence confidence: {confidence:.0f}%
                </p>

            </div>

        </div>

        <div style="
            height:7px;
            border-radius:5px;
            background:var(--border-subtle);
            margin:8px 0 12px;
        ">

            <div style="
                width:{confidence}%;
                height:7px;
                border-radius:5px;
                background:{ring_color};
            "></div>

        </div>

        {reasons_html}

        {evidence_html}

        <p style="
            font-size:12px;
            color:var(--text-secondary);
            margin-top:10px;
        ">

            {_esc(limitation)}

            This score does not guarantee seller reliability.

        </p>

    </div>
    """)




# ============================================================================
# KEY SPECIFICATIONS
# ============================================================================

def _render_key_specs(top: dict):
    rows_html = ""

    for spec in (top.get("specs_matched") or []):

        if str(spec).strip().lower() == (
            "detailed specifications unavailable"
        ):
            continue
        rows_html += (
            f'<div class="keyspec-row"><span class="checklist-icon-good">✓</span>'
            f'<span>{_esc(spec)}</span></div>'
        )

    if top.get("specs_warning"):
        rows_html += (
            f'<div class="keyspec-row"><span class="checklist-icon-warn">⚠</span>'
            f'<span>{_esc(top["specs_warning"])}</span></div>'
        )

    if not rows_html:
        rows_html = '<div class="keyspec-row"><span>No confirmed specifications available for this listing.</span></div>'

    st.markdown(f"""
    <div class="info-card">
        <p class="info-card-title">📋 Key Specifications</p>
        {rows_html}
    </div>
    """, unsafe_allow_html=True)


# ============================================================================
# RED FLAGS / FILTERED NOTE / BOTTOM LINE / FOLLOW-UPS
# ============================================================================

def _render_red_flags(red_flags: list):
    """
    red_flags is a list of DICTS: {id, title, risk_score, risk_level,
    reasons}. Each one is rendered as its own detail box — never dumped
    as a raw dict into the page.
    """
    if not red_flags:
        return

    st.markdown('<p class="section-eyebrow">⚠️ Pricing Risk Flags</p>', unsafe_allow_html=True)

    for flag in red_flags:
        title = flag.get("title", "Untitled product")
        risk_score = flag.get("risk_score")
        risk_level = flag.get("risk_level")
        reasons = flag.get("reasons") or []

        score_text = f"{risk_score}/100" if risk_score is not None else "N/A"
        risk_key = str(risk_level or "").strip().upper()
        level_label, level_color = RISK_LEVEL_STYLE.get(risk_key, ("Unknown", "var(--danger)"))

        reasons_html = "".join(
            f'<div class="keyspec-row"><span>•</span><span>{_esc(r)}</span></div>' for r in reasons
        )

        st.markdown(f"""
        <div class="info-card" style="border-color: var(--danger); margin-bottom:10px;">
            <p class="info-card-title" style="color:var(--danger);">⚠️ {_esc(title)}</p>
            <p style="font-size:12px; color:var(--text-secondary); margin:0 0 8px;">
                Risk score: <b style="color:{level_color};">{_esc(score_text)} ({_esc(level_label)})</b>
            </p>
            {reasons_html}
        </div>
        """, unsafe_allow_html=True)


def _render_filtered_note(note: str):
    if not note:
        return
    st.markdown(f'<div class="info-banner">ℹ️ {_esc(note)}</div>', unsafe_allow_html=True)


def _render_bottom_line(bottom_line: str):
    if not bottom_line:
        return
    st.markdown(f"""
    <div class="bottomline-box">
        <p class="bottomline-title">⭐ Bottom Line</p>
        <p class="bottomline-text">{_esc(bottom_line)}</p>
    </div>
    """, unsafe_allow_html=True)


def _render_follow_up_chips(suggestions: list, render_key: str):
    clean_suggestions = []
    for suggestion in suggestions or []:
        text = str(suggestion or "").strip()
        if text and text not in clean_suggestions:
            clean_suggestions.append(text)

    if not clean_suggestions:
        return

    clean_suggestions = clean_suggestions[:4]

    st.markdown(
        '<p class="ask-next-title">💬 You might want to ask</p>',
        unsafe_allow_html=True,
    )

    cols = st.columns(len(clean_suggestions))
    for i, suggestion in enumerate(clean_suggestions):
        with cols[i]:
            if st.button(
                f"💬 {suggestion}",
                key=f"chip_{render_key}_{i}",
                use_container_width=True,
            ):
                st.session_state.pending_chip_prompt = suggestion
                st.rerun()

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def render_recommendation_card(structured: dict, last_shown_deals: list = None, render_key: str = ""):
    if not structured:
        return

    last_shown_deals = last_shown_deals or []
    top = structured.get("top_pick") or {}

    if not top:
        st.info("No recommendation details are available for this turn.")
        return

    _render_top_pick_full(
        top, last_shown_deals, render_key
    )

    full_product = _find_full_product(
        top.get("id"), last_shown_deals
    )

    unverified = full_product.get(
        "unverified_preferences", []
    ) or []

    if unverified and not top.get("specs_warning"):
        st.warning(
            "Some requested preferences could not be "
            "verified from the available product data: "
            + ", ".join(map(str, unverified))
            + ". Check the seller's specifications "
            "before purchasing."
        )
    _render_alternatives(structured.get("alternatives") or [], render_key, last_shown_deals)
    _render_filtered_note(structured.get("filtered_out_note"))

    st.markdown('<p class="section-eyebrow">Deal Breakdown</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        _render_why_best_match(top)
    with col2:
        _render_pricing_trust(top, last_shown_deals)
    with col3:
        _render_key_specs(top)

    _render_red_flags(structured.get("red_flags") or [])
    _render_bottom_line(structured.get("bottom_line"))
    _render_follow_up_chips(structured.get("follow_up_suggestions") or [], render_key)