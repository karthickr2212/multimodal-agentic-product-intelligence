import json

from dotenv import load_dotenv
from anthropic import Anthropic

from src.tools.text_retrieval_tool import (
    search_products_by_text
)


load_dotenv()

client = Anthropic()

MODEL_NAME = "claude-sonnet-4-6"


tools = [
    {
        "name": "search_products_by_text",
        "description": (
            "Search the product catalogue using "
            "a natural language product description."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Product description to search for"
                    )
                }
            },
            "required": ["query"]
        }
    }
]


SYSTEM_PROMPT = (
    "You are a product intelligence assistant. "
    "Use available tools to search the catalogue. "
    "Never invent products or claim exact matches "
    "without sufficient evidence. "
    "Similarity scores are not probabilities."
)


def run_agent(user_query):

    print("\nUser query:", user_query)

    messages = [
        {
            "role": "user",
            "content": user_query
        }
    ]

    for _ in range(3):

        response = client.messages.create(
            model=MODEL_NAME,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages
        )

        print("\nToken usage:")
        print("Input tokens:", response.usage.input_tokens)
        print("Output tokens:", response.usage.output_tokens)

        if response.stop_reason != "tool_use":

            return "\n".join(
                block.text
                for block in response.content
                if block.type == "text"
            )

        messages.append({
            "role": "assistant",
            "content": response.content
        })

        tool_results = []

        for block in response.content:

            if block.type != "tool_use":
                continue

            print("\nTool selected:", block.name)

            if block.name == "search_products_by_text":

                result = search_products_by_text(
                    query=block.input["query"]
                )

                print("\nRetrieved products:")
                print(json.dumps(result, indent=2))

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result)
                })

        messages.append({
            "role": "user",
            "content": tool_results
        })

    return "Agent stopped after reaching the tool-call limit."


if __name__ == "__main__":

    query = input("Enter product query: ")

    answer = run_agent(query)

    print("\nFinal response:")

    print(answer)