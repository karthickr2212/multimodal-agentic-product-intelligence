import json
import logging
from pathlib import Path

import streamlit as st

from src.feedback.feedback_store import save_feedback
from src.guardrails.product_guardrails import (
    MAX_QUERY_LENGTH,
    SIMILARITY_THRESHOLD,
    validate_query,
)

st.set_page_config(
    page_title="Product Intelligence",
    page_icon="🔍",
    layout="wide",
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "train_images"
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
NUM_PRODUCTS = 2000

MODES = ["Direct Retrieval", "AI-Assisted Search", "Agentic Search"]
DESCRIPTIONS = {
    "Direct Retrieval": "Fast semantic search using local CLIP embeddings.",
    "AI-Assisted Search": "Retrieve products, filter evidence, and generate a grounded answer.",
    "Agentic Search": "Let the agent select tools and verify catalogue evidence.",
}


@st.cache_resource
def load_retrieval_tool():
    from src.tools.text_retrieval_tool import search_products_by_text
    return search_products_by_text


@st.cache_resource
def load_rag_pipeline():
    from src.agents.rag_pipeline import rag_pipeline
    return rag_pipeline


@st.cache_resource
def load_dynamic_agent():
    from src.agents.langgraph_agent import run_agent
    return run_agent


def parse_output(output):
    if isinstance(output, str):
        try:
            return json.loads(output)
        except (json.JSONDecodeError, TypeError):
            return output
    return output


def unique_products(products):
    seen = set()
    result = []
    for product in products:
        if not isinstance(product, dict):
            continue
        product_id = product.get("product_id")
        if not product_id or product_id in seen:
            continue
        seen.add(product_id)
        result.append(product)
    return result


def extract_agent_products(result):
    products = []
    for tool in result.get("tool_results", []):
        if tool.get("tool_name") != "search_products":
            continue
        if tool.get("status") == "error":
            continue
        output = parse_output(tool.get("result"))
        if isinstance(output, list):
            products.extend(output)
    return unique_products(products)


@st.cache_data(show_spinner=False)
def load_catalogue_metadata():
    """Map catalogue IDs to their original titles and image filenames."""
    if not CSV_PATH.is_file():
        logger.warning("Catalogue CSV not found: %s", CSV_PATH)
        return {}

    import pandas as pd

    df = pd.read_csv(
        CSV_PATH,
        usecols=["posting_id", "title", "image"],
        nrows=NUM_PRODUCTS,
    )
    df["posting_id"] = df["posting_id"].astype(str)
    return {
        row.posting_id: {"title": row.title, "image": row.image}
        for row in df.itertuples(index=False)
    }


def safe_image_path(image_name):
    """Resolve only a local catalogue image filename."""
    if not isinstance(image_name, str) or not image_name.strip():
        return None
    image_name = image_name.strip()
    if Path(image_name).name != image_name or "\\\\" in image_name:
        return None
    if Path(image_name).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        return None
    root = IMAGE_DIR.resolve()
    path = (root / image_name).resolve()
    if not path.is_relative_to(root):
        return None
    return path if path.is_file() else None


def show_product(product, index=None, verified=False, mode=None):
    title = str(product.get("title") or "Title unavailable")
    product_id = str(product.get("product_id") or "Unavailable")
    score = product.get("similarity_score")
    metadata = load_catalogue_metadata().get(product_id, {})
    image_name = product.get("image") or metadata.get("image")
    image_path = safe_image_path(image_name)

    with st.container(border=True):
        image_col, details = st.columns([1, 4])
        with image_col:
            if image_path is not None:
                try:
                    st.image(
                        str(image_path),
                        caption="Catalogue image",
                        use_container_width=True,
                    )
                except (OSError, ValueError):
                    logger.exception("Could not display image: %s", image_path)
                    st.caption("Catalogue image could not be opened.")
            else:
                st.caption("Catalogue image unavailable.")

        with details:
            prefix = f"{index}. " if index is not None else ""
            st.markdown(f"**{prefix}{title}**")
            st.caption(f"Product ID: {product_id}")

            if score is not None:
                st.write(f"Similarity: **{float(score):.4f}**")

            if image_name:
                st.caption(f"Image filename: {image_name}")

            if verified:
                st.caption("Verified catalogue evidence · Human review recommended")
            elif mode == "Direct Retrieval":
                if score is not None:
                    label = (
                        "Above similarity threshold"
                        if float(score) >= SIMILARITY_THRESHOLD
                        else "Below similarity threshold"
                    )
                    st.caption(f"{label} · Review product details")
            elif mode:
                st.caption("Retrieved candidate · Not approved as AI evidence")


def render_tool_output(output):
    output = parse_output(output)
    if isinstance(output, (dict, list)):
        st.json(output)
    elif output is None:
        st.caption("No output recorded.")
    else:
        st.text(str(output))


def show_agent_trace(result):
    calls = result.get("tool_calls", [])
    outputs = result.get("tool_results", [])
    verified = result.get("approved_products", [])

    c1, c2, c3 = st.columns(3)
    c1.metric("Selected calls", len(calls))
    c2.metric("Tool results", len(outputs))
    c3.metric("Verified products", len(verified))

    if not calls and not outputs:
        st.info("No tools were executed for this request.")
        return

    st.caption("Tool calls are matched to results by ID, not by list position.")
    results_by_id = {
        item.get("tool_call_id"): item
        for item in outputs
        if item.get("tool_call_id")
    }
    matched = set()

    for index, call in enumerate(calls, 1):
        call_id = call.get("tool_call_id")
        output = results_by_id.get(call_id) if call_id else None
        name = call.get("tool_name", "Unknown tool")
        status = (output.get("status") or "unknown") if output else "No matching result"

        with st.expander(f"Step {index} · {name} · {status}"):
            st.caption(f"Tool call ID: {call_id or 'Not recorded'}")
            left, right = st.columns(2)
            with left:
                st.markdown("**Input**")
                st.json(call.get("arguments", {}))
            with right:
                st.markdown("**Output**")
                if output is not None:
                    render_tool_output(output.get("result"))
                    matched.add(id(output))
                else:
                    st.warning("No matching tool result was recorded.")

    unmatched = [item for item in outputs if id(item) not in matched]
    if unmatched:
        st.warning("Some tool results could not be matched to a recorded call.")
        for item in unmatched:
            st.caption(
                f"{item.get('tool_name', 'Unknown tool')} · "
                f"{item.get('status') or 'unknown'}"
            )
            render_tool_output(item.get("result"))


def show_feedback(products, search_id, query):
    eligible = [
        p for p in products
        if p.get("product_id") and p.get("similarity_score") is not None
    ]
    if not eligible:
        return

    st.markdown("**Was a retrieved product relevant to your search?**")
    selected_id = st.selectbox(
        "Product",
        options=[p["product_id"] for p in eligible],
        format_func=lambda pid: next(
            f"{p.get('title', 'Title unavailable')} · {pid}"
            for p in eligible if p["product_id"] == pid
        ),
        key=f"feedback_product_{search_id}",
    )
    selected = next(p for p in eligible if p["product_id"] == selected_id)
    feedback_key = (search_id, selected_id)
    already_saved = feedback_key in st.session_state.submitted_feedback

    if already_saved:
        st.success("Feedback already saved for this product and search.")
        return

    feedback = st.radio(
        "Your feedback",
        ["Match", "Not a match", "Unsure"],
        index=None,
        horizontal=True,
        key=f"feedback_rating_{search_id}_{selected_id}",
    )
    mapping = {"Match": "match", "Not a match": "not_match", "Unsure": "unsure"}

    if st.button(
        "Submit feedback",
        disabled=feedback is None,
        key=f"feedback_submit_{search_id}_{selected_id}",
    ):
        try:
            save_feedback(
                query=query,
                product_id=selected_id,
                similarity_score=selected["similarity_score"],
                feedback=mapping[feedback],
            )
            st.session_state.submitted_feedback.add(feedback_key)
            st.success("Feedback saved successfully.")
        except Exception:
            logger.exception("Feedback save failed")
            st.error("Unable to save feedback. Check the application logs.")


defaults = {
    "products": [],
    "search_query": "",
    "search_mode": "",
    "search_id": 0,
    "search_result": None,
    "submitted_feedback": set(),
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.title("Product Intelligence")
st.caption("Search the catalogue, inspect AI decisions, and review product evidence.")

with st.container(border=True):
    mode = st.radio("Search mode", MODES, horizontal=True)
    st.caption(DESCRIPTIONS[mode])
    with st.form("search_form"):
        query = st.text_input(
            "Describe the product or enter a product ID",
            placeholder="e.g. Women's black handbag with shoulder strap",
            max_chars=MAX_QUERY_LENGTH,
        )
        submitted = st.form_submit_button("Search products", type="primary")

if submitted:
    st.session_state.products = []
    st.session_state.search_result = None
    st.session_state.search_query = ""
    st.session_state.search_mode = ""
    st.session_state.search_id += 1

    valid, message = validate_query(query)
    if not valid:
        st.warning(message)
    else:
        clean_query = query.strip()
        try:
            with st.spinner("Searching the catalogue..."):
                result = None
                if mode == "Direct Retrieval":
                    products = load_retrieval_tool()(query=clean_query, top_k=5)
                elif mode == "AI-Assisted Search":
                    result = load_rag_pipeline().invoke({
                        "query": clean_query,
                        "raw_products": [],
                        "retrieved_products": [],
                        "answer": "",
                        "decision": "",
                        "reason": "",
                    })
                    products = result.get("raw_products", [])
                else:
                    result = load_dynamic_agent()(clean_query)
                    products = extract_agent_products(result)

                st.session_state.products = unique_products(products)
                st.session_state.search_result = result
                st.session_state.search_query = clean_query
                st.session_state.search_mode = mode
        except Exception:
            logger.exception("Search failed")
            st.error("Search could not be completed. Check the application logs.")

products = st.session_state.products
result = st.session_state.search_result
active_mode = st.session_state.search_mode
searched = bool(st.session_state.search_query)
is_agentic = active_mode == "Agentic Search"
is_direct = active_mode == "Direct Retrieval"

if not searched:
    st.info("Enter a product description to start searching.")
    st.markdown("**Try an example**")
    a, b, c = st.columns(3)
    a.code("Cnk croc effect chain strap crossbody bag")
    b.code("train_1220997311")
    c.code("Women's handbag under 500 rupees")
else:
    if result is None:
        verified = []
    elif is_agentic:
        verified = unique_products(result.get("approved_products", []))
    else:
        verified = unique_products(result.get("retrieved_products", []))

    verified_ids = {p["product_id"] for p in verified}
    decision = result.get("decision", "unknown") if result is not None else "direct_retrieval"

    st.subheader("Search overview")
    st.caption(f"{active_mode} · {st.session_state.search_query}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Retrieved candidates", len(products))
    c2.metric("Verified products", len(verified) if result is not None else "—")
    c3.metric("Decision", decision.replace("_", " ").title())

    if is_direct:
        st.subheader("Product results")
        st.caption("Similarity is a ranking score, not a match probability.")
        if products:
            show_product(products[0], index=1, mode=active_mode)
            if len(products) > 1:
                with st.expander(f"View other retrieved candidates ({len(products) - 1})"):
                    for index, product in enumerate(products[1:], 2):
                        show_product(product, index=index, mode=active_mode)
        else:
            st.info("No products were returned.")
    else:
        st.subheader("Agent recommendation" if is_agentic else "AI recommendation")

        if verified:
            for index, product in enumerate(verified, 1):
                show_product(product, index=index if len(verified) > 1 else None, verified=True)
        elif decision == "insufficient_evidence":
            st.warning("No verified catalogue evidence was available.")
        else:
            st.caption("No verified products were returned.")

        with st.expander("Read full AI response", expanded=not bool(verified)):
            st.write(result.get("answer") or "No answer returned.")

        if verified:
            st.caption("Verified evidence still requires human review.")

        if products:
            with st.expander(f"View retrieved candidates ({len(products)})"):
                st.caption("Similarity is a ranking score, not a match probability.")
                for index, product in enumerate(products, 1):
                    show_product(
                        product,
                        index=index,
                        verified=product["product_id"] in verified_ids,
                        mode=active_mode,
                    )
        elif verified:
            st.caption("No similarity-ranked search candidates were returned.")
        else:
            st.caption("No similarity-ranked candidates were returned.")

    if products:
        with st.expander("Give product feedback", expanded=False):
            show_feedback(
                products,
                st.session_state.search_id,
                st.session_state.search_query,
            )

    detail_label = "Agent execution trace" if is_agentic else "Technical details"
    with st.expander(detail_label, expanded=False):
        if is_agentic:
            show_agent_trace(result)
        else:
            st.write(f"Search mode: {active_mode}")
            st.write(f"Candidates retrieved: {len(products)}")
            st.write(f"Similarity threshold: {SIMILARITY_THRESHOLD:.2f}")
        if result is not None:
            st.write(f"Guardrail decision: {decision}")
            st.write(f"Reason: {result.get('reason') or 'No reason provided.'}")
            st.write(f"Verified evidence: {len(verified)}")

st.divider()
st.caption("CLIP · LangGraph · Claude · RAG · Guardrails · Human Feedback")
