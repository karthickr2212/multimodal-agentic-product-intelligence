import streamlit as st

from src.feedback.feedback_store import save_feedback
from src.guardrails.product_guardrails import (
    SIMILARITY_THRESHOLD,
    MAX_QUERY_LENGTH,
)
from src.tools.text_retrieval_tool import (
    search_products_by_text,
)


st.set_page_config(
    page_title="Multimodal Product Intelligence",
    page_icon="🔍",
    layout="wide",
)

st.title("Multimodal Product Intelligence")

st.caption(
    "AI-powered product retrieval "
    "with human feedback"
)


if "products" not in st.session_state:
    st.session_state.products = []

if "search_query" not in st.session_state:
    st.session_state.search_query = ""

if "search_id" not in st.session_state:
    st.session_state.search_id = 0


# -----------------------------
# Product search
# -----------------------------

query = st.text_input(
    "Describe the product",
    placeholder="Women's black handbag with shoulder strap",
    max_chars=MAX_QUERY_LENGTH,
)

if st.button(
    "Search products",
    type="primary",
):

    if not query.strip():
        st.warning("Please enter a product description.")

    else:

        with st.spinner("Searching catalogue..."):

            products = search_products_by_text(
                query=query.strip(),
                top_k=5,
            )

        st.session_state.products = products
        st.session_state.search_query = query.strip()
        st.session_state.search_id += 1


products = st.session_state.products


# -----------------------------
# Display retrieval results
# -----------------------------

if products:

    st.subheader("Retrieved products")

    st.write(
        f"Query: {st.session_state.search_query}"
    )

    for index, product in enumerate(
        products,
        start=1,
    ):

        score = float(
            product["similarity_score"]
        )

        with st.container(border=True):

            st.markdown(
                f"**{index}. {product['title']}**"
            )

            col1, col2 = st.columns([3, 1])

            with col1:

                st.caption(
                    f"Product ID: "
                    f"{product['product_id']}"
                )

            with col2:

                st.metric(
                    "Similarity",
                    f"{score:.4f}",
                )

            if score >= SIMILARITY_THRESHOLD:

                st.success(
                    "Passed similarity threshold"
                )

            else:

                st.warning(
                    "Below similarity threshold"
                )


    # -----------------------------
    # Human feedback
    # -----------------------------

    st.divider()

    st.subheader("Human feedback")

    st.caption(
        "Review the candidates and select "
        "whether the chosen product matches "
        "your query."
    )

    selected_index = st.selectbox(
        "Select a product to review",
        options=list(range(len(products))),
        format_func=lambda i: (
            products[i]["title"]
        ),
        key=(
            f"product_{st.session_state.search_id}"
        ),
    )

    feedback = st.radio(
        "Is this product a match?",
        options=[
            "Match",
            "Not a match",
            "Unsure",
        ],
        horizontal=True,
        key=(
            f"feedback_{st.session_state.search_id}"
        ),
    )

    feedback_mapping = {
        "Match": "match",
        "Not a match": "not_match",
        "Unsure": "unsure",
    }

    if st.button("Submit feedback"):

        selected_product = products[
            selected_index
        ]

        save_feedback(
            query=st.session_state.search_query,
            product_id=selected_product[
                "product_id"
            ],
            similarity_score=selected_product[
                "similarity_score"
            ],
            feedback=feedback_mapping[
                feedback
            ],
        )

        st.success(
            "Feedback saved successfully!"
        )


else:

    st.info(
        "Enter a product description "
        "to start searching."
    )