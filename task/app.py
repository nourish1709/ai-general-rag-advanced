import asyncio
import os

from task.chat.chat_completion_client import ChatCompletionClient
from task.embeddings.embeddings_client import EmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

# TODO:
# Create system prompt with info that it is RAG powered assistant.
# Explain user message structure (firstly will be provided RAG context and the user question).
# Provide instructions that LLM should use RAG Context when answer on User Question, will restrict LLM to answer
# questions that are not related microwave usage, not related to context or out of history scope
# SYSTEM_PROMPT = """
# """
SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about microwave usage.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
"""

# TODO:
# Provide structured system prompt, with RAG Context and User Question sections.
# USER_PROMPT = """
# """
USER_PROMPT = """##RAG CONTEXT:
{context}


##USER QUESTION: 
{query}"""

# TODO:
# - create embeddings client with 'text-embedding-3-small-' model
# - create chat completion client
# - create text processor, DB config: {'host': 'localhost','port': 5433,'database': 'vectordb','user': 'postgres','password': 'postgres'}
# ---
# Create method that will run console chat with such steps:
# - get user input from console
# - retrieve context
# - perform augmentation
# - perform generation
# - it should run in `while` loop (since it is console chat)
embeddings_client = EmbeddingsClient('text-embedding-3-small', OPENAI_API_KEY)
chat_completion_client = ChatCompletionClient('gpt-4o', OPENAI_API_KEY)
db_config = {'host': 'localhost', 'port': 5433, 'database': 'vectordb', 'user': 'postgres', 'password': 'postgres'}
text_processor = TextProcessor(embeddings_client=embeddings_client, db_config=db_config)

text_processor.process_text_file('embeddings/microwave_manual.txt', 300, 5, 384, True)


def augment_prompt(query: str, context: str) -> str:
    print(f"\n🔗 STEP 2: AUGMENTATION\n{'-' * 100}")

    augmented_prompt = USER_PROMPT.format(
        context=context,
        query=query
    )

    print(f"{augmented_prompt}\n{'=' * 100}")
    return augmented_prompt


def generate_answer(augmented_prompt: str) -> str:
    print(f"\n🤖 STEP 3: GENERATION\n{'-' * 100}")

    messages = [
        Message(Role.SYSTEM, SYSTEM_PROMPT),
        Message(Role.USER, augmented_prompt)
    ]
    response = chat_completion_client.get_completion(messages, True)
    print(f"AI Response: {response.content}\n{'=' * 100}")
    return response.content


def main():
    print("🎯 Microwave RAG Assistant")

    while True:
        user_question = input("\n> ").strip()
        # user_question = 'What safety precautions should be taken to avoid exposure to excessive microwave energy?'
        # Step 1: Retrieval
        context = text_processor.search(SearchMode.COSINE_DISTANCE, user_question, 5, 1, 384)

        augmented_prompt = augment_prompt(user_question, context)

        generate_answer(augmented_prompt)

        # Step 2: Augmentation
        # augmented_prompt = rag.augment_prompt(user_question, context)
        # Step 3: Generation
        # answer = rag.generate_answer(augmented_prompt)


# TODO:
#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml

asyncio.run(main())
