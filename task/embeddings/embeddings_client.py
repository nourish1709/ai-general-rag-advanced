import json
from typing import List, Dict

import requests

from task.models.message import Message
from task.models.role import Role


# TODO:
# ---
# https://platform.openai.com/docs/api-reference/embeddings
# ---
# Implement EmbeddingsClient:
# - constructor should apply model name and api key
# - endpoint is https://api.openai.com/v1/embeddings
# - create method `get_embeddings` that will generate embeddings for input list (don't forget about dimensions)
#   with Embedding model and return back a dict with indexed embeddings (key is index from input list and value vector list)

class EmbeddingsClient:
    _endpoint: str
    _api_key: str

    def __init__(self, model_name: str, api_key: str):
        if not api_key or api_key.strip() == "":
            raise ValueError("API key cannot be null or empty")

        self._endpoint = 'https://api.openai.com/v1/embeddings'
        self._api_key = "Bearer " + api_key
        self._model_name = model_name

    # Hint:
    # Request:
    # curl https://api.openai.com/v1/embeddings \
    #   -H "Content-Type: application/json" \
    #   -H "Authorization: Bearer $OPENAI_API_KEY" \
    #   -d '{
    #     "input": "Your text string goes here",
    #     "model": "text-embedding-3-small",
    #     "dimensions": 384
    #   }'
    #
    #  Response JSON:
    #  {
    #     "data": [
    #         {
    #             "embedding": [
    #                 0.19686688482761383,
    #                 ...
    #             ],
    #             "index": 0,
    #             "object": "embedding"
    #         }
    #     ],
    #     ...
    #  }
    # def get_embeddings(self, input_content: str | list[str], dimensions=384) -> dict[str, str]:
    def get_embeddings(self, input_content: str | list[str], dimensions=384) -> list:
        headers = {
            "Authorization": self._api_key,
            "Content-Type": "application/json"
        }
        request_body = {
            "input": input_content,
            "model": self._model_name,
            "dimensions": dimensions
        }
        response = requests.post(url=self._endpoint, headers=headers, data=json.dumps(request_body))
        if response.status_code == 200:
            data = response.json()
            data = data.get("data", [])
            if data:
                embeddings = []
                for embedding in data:
                    if embedding.get('object', '') == 'embedding':
                        embeddings.insert(embedding.get('index', 0), embedding.get('embedding', []))

                return embeddings
                # content = data[0].get("embedding", [])
                # embeddings = {str(i): v for i, v in enumerate(content)}
                # return embeddings
            raise ValueError("No Choice has been present in the response")
        else:
            raise Exception(f"HTTP {response.status_code}: {response.text}")
