import os
from mistralai import Mistral
from langfuse import get_client

mistral_api_key = os.environ["MISTRAL_API_KEY"]
mistral_model = "mistral-large-latest"

langfuse = get_client()

client = Mistral(api_key=mistral_api_key)

from langfuse import get_client

"""
# Raises an error that names invalid credentials if the keys or the host are wrong
langfuse.auth_check()

# Create a span using a context manager
with langfuse.start_as_current_observation(as_type="span", name="process-request") as span:
    # Your processing logic here
    span.update(output="Processing complete")

    # Create a nested generation for an LLM call
    with langfuse.start_as_current_observation(as_type="generation", name="llm-response", model="gpt-3.5-turbo") as generation:
        # Your LLM call logic here
        generation.update(output="Generated response")

# All spans are automatically closed when exiting their context blocks


# Flush events in short-lived applications
langfuse.flush()
"""


def main():
    print("Hello from hackathon-mistral!")

    langfuse.trace("hackathon-mistral")

    chat_response = client.chat.complete(
    model = mistral_model,
    messages = [
        {
            "role": "user",
            "content": "What is the best French cheese?",
        },
    ]
)


if __name__ == "__main__":
    main()
