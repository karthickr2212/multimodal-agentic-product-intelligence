import json

import streamlit as st

from src.feedback.feedback_store import save_feedback

from src.guardrails.product_guardrails import (
    MAX_QUERY_LENGTH,
    SIMILARITY_THRESHOLD,
    validate_query,
)


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Product Intelligence",
    page_icon="🔍",
    layout="centered",
)


# --------------------------------
# MODEL AND AGENT LOADERS
# --------------------------------

@st.cache_resource
def load_retrieval_tool():

    from src.tools.text_retrieval_tool import (
        search_products_by_text
    )

    return search_products_by_text


@st.cache_resource
def load_rag_pipeline():

    from src.agents.rag_pipeline import (
        rag_pipeline
    )

    return rag_pipeline


@st.cache_resource
def load_dynamic_agent():

    from src.agents.langgraph_agent import (
        run_agent
    )

    return run_agent


# --------------------------------
# EXTRACT AGENT SEARCH RESULTS
# --------------------------------

def extract_agent_products(agent_result):

    products = []

    for tool in agent_result.get(
        "tool_results",
        []
    ):

        if tool.get("tool_name") != "search_products":
            continue

        result = tool.get("result")

        if isinstance(result, str):

            try:

                result = json.loads(result)

            except json.JSONDecodeError:

                continue

        if isinstance(result, list):

            products.extend(result)

    return products


# --------------------------------
# SESSION STATE
# --------------------------------

defaults = {

    "products": [],

    "search_query": "",

    "search_mode": "",

    "search_id": 0,

    "rag_result": None,

    "submitted_feedback": set(),

}


for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# --------------------------------
# PRODUCT CARD
# --------------------------------

def show_product(
    product,
    index,
    approved_ids,
    search_mode
):

    score = float(
        product["similarity_score"]
    )

    with st.container(border=True):

        st.markdown(
            f"**{index}. {product['title']}**"
        )

        st.caption(
            f"Product ID: {product['product_id']}"
        )

        st.write(
            f"Similarity: {score:.4f}"
        )

        if search_mode == "AI-Assisted Search":

            if product["product_id"] in approved_ids:

                st.caption(
                    "Passed AI evidence filter"
                )

            else:

                st.caption(
                    "Available for human review"
                )

        elif search_mode == "Agentic Search":

            st.caption(
                "Retrieved by agent tool — "
                "verification recommended"
            )

        elif score >= SIMILARITY_THRESHOLD:

            st.caption(
                "Passed similarity threshold"
            )

        else:

            st.caption(
                "Below similarity threshold — "
                "review recommended"
            )


# --------------------------------
# APPLICATION HEADER
# --------------------------------

st.title("🔍 Product Intelligence")

st.caption(
    "Multimodal and Agentic AI-powered "
    "product discovery"
)


# --------------------------------
# SEARCH INTERFACE
# --------------------------------

with st.form("search_form"):

    search_mode = st.radio(

        "Search mode",

        [
            "Direct Retrieval",
            "AI-Assisted Search",
            "Agentic Search",
        ],

        horizontal=True,

    )

    query = st.text_input(

        "Describe the product or enter a product ID",

        placeholder=(
            "Women's black handbag with shoulder strap"
        ),

        max_chars=MAX_QUERY_LENGTH,

    )

    submitted = st.form_submit_button(

        "Search products",

        type="primary"

    )


# --------------------------------
# SEARCH EXECUTION
# --------------------------------

if submitted:

    st.session_state.products = []

    st.session_state.rag_result = None

    st.session_state.search_query = ""

    st.session_state.search_mode = ""

    st.session_state.search_id += 1


    # Input validation

    is_valid, message = validate_query(query)

    if not is_valid:

        st.warning(message)

    else:

        clean_query = query.strip()

        try:

            with st.spinner(
                "Searching the catalogue..."
            ):

                # ----------------------------
                # MODE 1: DIRECT RETRIEVAL
                # ----------------------------

                if search_mode == "Direct Retrieval":

                    products = load_retrieval_tool()(

                        query=clean_query,

                        top_k=5

                    )


                # ----------------------------
                # MODE 2: AI-ASSISTED SEARCH
                # ----------------------------

                elif search_mode == "AI-Assisted Search":

                    result = load_rag_pipeline().invoke({

                        "query": clean_query,

                        "raw_products": [],

                        "retrieved_products": [],

                        "answer": "",

                        "decision": "",

                        "reason": "",

                    })

                    st.session_state.rag_result = result

                    products = result.get(

                        "raw_products",

                        []

                    )


                # ----------------------------
                # MODE 3: AGENTIC SEARCH
                # ----------------------------

                elif search_mode == "Agentic Search":

                    agent = load_dynamic_agent()

                    result = agent(clean_query)

                    st.session_state.rag_result = result

                    products = extract_agent_products(
                        result
                    )


                # Store results

                st.session_state.products = products

                st.session_state.search_query = clean_query

                st.session_state.search_mode = search_mode


        except Exception as error:

            st.session_state.products = []

            st.session_state.rag_result = None

            st.error(

                "Search could not be completed. "

                "Check the application logs."

            )

            print(f"Search error: {error}")


# --------------------------------
# RETRIEVE SESSION RESULTS
# --------------------------------

products = st.session_state.products

result = st.session_state.rag_result

has_searched = bool(
    st.session_state.search_query
)

is_agentic = (

    st.session_state.search_mode

    == "Agentic Search"

)

approved_products = (

    result.get("retrieved_products", [])

    if result is not None and not is_agentic

    else []

)

approved_ids = {

    p["product_id"]

    for p in approved_products

}


# --------------------------------
# DISPLAY SEARCH RESULTS
# --------------------------------

if has_searched:

    st.divider()


    # --------------------------------
    # AGENT EXECUTION
    # --------------------------------

    if is_agentic and result is not None:

        st.subheader("Agent execution")

        tool_calls = result.get(

            "tool_calls",

            []

        )

        tool_results = result.get(

            "tool_results",

            []

        )

        col1, col2 = st.columns(2)

        col1.metric(

            "Tool calls",

            len(tool_calls)

        )

        col2.metric(

            "Execution mode",

            "Dynamic"

        )


        with st.expander(

            "View agent execution steps",

            expanded=True

        ):

            if not tool_calls:

                st.write(

                    "No tools were executed."

                )

            for index, call in enumerate(

                tool_calls,

                start=1

            ):

                st.markdown(

                    f"**Step {index}: "

                    f"{call['tool_name']}**"

                )

                st.json(

                    call["arguments"]

                )


    # --------------------------------
    # AGENT RECOMMENDATION
    # --------------------------------

    if is_agentic and result is not None:

        st.subheader("Agent recommendation")

        st.caption(

            "Agent-level guardrails are not "

            "yet integrated. Verify the "

            "recommendation against the "

            "returned tool evidence."

        )

        st.write(

            result.get("answer", "")

        )


        with st.expander(

            "View raw tool evidence"

        ):

            if not tool_results:

                st.write(

                    "No tool evidence available."

                )

            for tool in tool_results:

                st.markdown(

                    f"**Tool: "

                    f"{tool.get('tool_name')}**"

                )

                st.code(

                    str(tool.get("result"))

                )


    # --------------------------------
    # AI-ASSISTED RECOMMENDATION
    # --------------------------------

    if result is not None and not is_agentic:

        st.subheader("AI recommendation")

        if result.get("decision") == "human_review":

            st.caption(

                "Please verify product details "

                "before making a decision."

            )

        st.write(

            result.get("answer", "")

        )

        if not approved_products and products:

            st.info(

                "No candidates passed the "

                "AI evidence filter. "

                "You can still review the "

                "retrieved products below."

            )


    # --------------------------------
    # PRODUCT RESULTS
    # --------------------------------

    st.subheader("Product results")

    st.caption(

        f"Showing {len(products)} results for: "

        f"{st.session_state.search_query}"

    )

    st.caption(

        "Similarity scores are not "

        "match probabilities."

    )

    if products:

        for index, product in enumerate(

            products,

            start=1

        ):

            show_product(

                product,

                index,

                approved_ids,

                st.session_state.search_mode

            )

    elif is_agentic:

        st.info(

            "No similarity-ranked product "

            "results were returned. "

            "Check the agent recommendation "

            "and raw tool evidence above."

        )

    else:

        st.info(

            "No products are available "

            "for review."

        )


    # --------------------------------
    # TECHNICAL DETAILS
    # --------------------------------

    with st.expander("Technical details"):

        st.write(

            f"Search mode: "

            f"{st.session_state.search_mode}"

        )

        st.write(

            f"Products retrieved: {len(products)}"

        )

        st.write(

            f"Similarity threshold: "

            f"{SIMILARITY_THRESHOLD:.2f}"

        )

        if is_agentic and result is not None:

            st.write(

                "Architecture: Dynamic "

                "LangGraph tool-calling agent"

            )

            st.write(

                f"Tool calls: "

                f"{len(result.get('tool_calls', []))}"

            )

            st.write(

                "Agent guardrails: "

                "Pending integration"

            )

        elif result is not None:

            st.write(

                f"Guardrail decision: "

                f"{result.get('decision', 'unknown')}"

            )

            st.write(

                f"Reason: "

                f"{result.get('reason', 'No reason provided.')}"

            )

            st.write(

                f"Products approved: "

                f"{len(approved_products)}"

            )

            if approved_products:

                st.write("Approved evidence:")

                for product in approved_products:

                    st.write(

                        f"- {product['product_id']} | "

                        f"{product['title']} | "

                        f"{float(product['similarity_score']):.4f}"

                    )

            else:

                st.write("No approved evidence.")


    # --------------------------------
    # HUMAN FEEDBACK
    # --------------------------------

    if products:

        with st.expander("Submit feedback"):

            st.caption(

                "Tell us whether a retrieved "

                "product is relevant to your query."

            )

            selected_index = st.selectbox(

                "Select a product",

                range(len(products)),

                format_func=lambda i: products[i]["title"],

                key=f"product_{st.session_state.search_id}",

            )

            selected_product = products[

                selected_index

            ]

            st.caption(

                f"Product ID: "

                f"{selected_product['product_id']} | "

                f"Similarity: "

                f"{float(selected_product['similarity_score']):.4f}"

            )

            feedback = st.radio(

                "Is this product relevant?",

                [

                    "Match",

                    "Not a match",

                    "Unsure"

                ],

                index=None,

                horizontal=True,

                key=(

                    f"feedback_"

                    f"{st.session_state.search_id}_"

                    f"{selected_product['product_id']}"

                ),

            )

            mapping = {

                "Match": "match",

                "Not a match": "not_match",

                "Unsure": "unsure",

            }

            feedback_key = (

                st.session_state.search_id,

                selected_product["product_id"],

            )

            already_saved = (

                feedback_key

                in st.session_state.submitted_feedback

            )

            if already_saved:

                st.success(

                    "Feedback already saved "

                    "for this search and product."

                )

            if st.button(

                "Submit feedback",

                disabled=(

                    already_saved

                    or feedback is None

                ),

            ):

                try:

                    save_feedback(

                        query=st.session_state.search_query,

                        product_id=selected_product["product_id"],

                        similarity_score=selected_product[
                            "similarity_score"
                        ],

                        feedback=mapping[feedback],

                    )

                    st.session_state.submitted_feedback.add(

                        feedback_key

                    )

                    st.success(

                        "Feedback saved successfully!"

                    )

                except Exception as error:

                    st.error(

                        "Unable to save feedback."

                    )

                    print(

                        f"Feedback error: {error}"

                    )


else:

    st.info(

        "Enter a product description "

        "or product ID to start searching."

    )


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(

    "CLIP · LangGraph · Claude · "

    "RAG · Agentic AI · Guardrails · "

    "Human Feedback"

)