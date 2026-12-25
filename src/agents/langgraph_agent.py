from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic

from langchain_core.messages import SystemMessage

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

from src.tools.agent_tools import (
    search_products,
    get_product_by_id
)


load_dotenv()


MODEL_NAME = "claude-sonnet-4-6"


SYSTEM_PROMPT = """
You are a product intelligence assistant.

Use search_products for natural language
product searches.

Use get_product_by_id only when the user
explicitly requests a product ID lookup
or additional catalogue metadata such as
an image filename.

Do not call get_product_by_id merely to
verify every search result.

Avoid redundant tool calls.

Never invent products or product attributes.

Similarity scores are not probabilities
and do not prove exact product matches.

Clearly mention uncertainty in the results.
"""


tools = [
    search_products,
    get_product_by_id
]


model = ChatAnthropic(
    model=MODEL_NAME,
    max_tokens=1024
)


model_with_tools = model.bind_tools(tools)


def agent_node(state: MessagesState):

    print("\nClaude is reasoning...")

    response = model_with_tools.invoke(
        [SystemMessage(content=SYSTEM_PROMPT)]
        + state["messages"]
    )

    return {
        "messages": [response]
    }


graph = StateGraph(MessagesState)


graph.add_node(
    "agent",
    agent_node
)


graph.add_node(
    "tools",
    ToolNode(tools)
)


graph.add_edge(
    START,
    "agent"
)


graph.add_conditional_edges(
    "agent",
    tools_condition
)


graph.add_edge(
    "tools",
    "agent"
)


app = graph.compile()


if __name__ == "__main__":

    query = input("Enter product query: ")

    result = app.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": query
                }
            ]
        },
        config={"recursion_limit": 8}
    )

    print("\nFinal response:")

    print(result["messages"][-1].text)