import json

from typing import TypedDict

from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from src.tools.text_retrieval_tool import (
    search_products_by_text
)


load_dotenv()


MODEL_NAME = "claude-sonnet-4-6"


class RAGState(TypedDict):

    query: str

    retrieved_products: list[dict]

    answer: str


model = ChatAnthropic(
    model=MODEL_NAME,
    max_tokens=1024
)


def retrieve_products(state: RAGState):

    print("\nStage 1: Retrieving catalogue evidence...")

    products = search_products_by_text(
        query=state["query"],
        top_k=5
    )

    return {
        "retrieved_products": products
    }


def generate_answer(state: RAGState):

    print("\nStage 2: Generating grounded response...")

    evidence = json.dumps(
        state["retrieved_products"],
        indent=2
    )

    system_prompt = """
    You are a product intelligence assistant.

    Answer using only the supplied catalogue evidence.

    Do not invent products, product IDs,
    colors, brands, prices or specifications.

    If a requested attribute cannot be verified,
    clearly state that it is unknown.

    Similarity scores measure retrieval relevance.
    They are not probabilities or proof of an exact match.

    Include product IDs as evidence references.

    If no retrieved product sufficiently answers
    the request, say so.
    """

    user_prompt = f"""
    User query:
    {state["query"]}

    Retrieved catalogue evidence:
    {evidence}

    Generate a helpful, grounded response.
    """

    response = model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    print("\nToken usage:")
    print("Input tokens:", response.usage_metadata["input_tokens"])
    print("Output tokens:", response.usage_metadata["output_tokens"])

    return {
        "answer": response.text
    }


graph = StateGraph(RAGState)


graph.add_node(
    "retrieval",
    retrieve_products
)


graph.add_node(
    "generation",
    generate_answer
)


graph.add_edge(
    START,
    "retrieval"
)


graph.add_edge(
    "retrieval",
    "generation"
)


graph.add_edge(
    "generation",
    END
)


app = graph.compile()


if __name__ == "__main__":

    query = input("Enter product query: ")

    result = app.invoke({
        "query": query,
        "retrieved_products": [],
        "answer": ""
    })

    print("\nRetrieved evidence:")

    print(json.dumps(
        result["retrieved_products"],
        indent=2
    ))

    print("\nFinal response:")

    print(result["answer"])