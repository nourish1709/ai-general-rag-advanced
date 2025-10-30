from enum import StrEnum

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import EmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: EmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    # TODO:
    # provide method `process_text_file` that will:
    #   - apply file name, chunk size, overlap, dimensions and bool of the table should be truncated
    #   - truncate table with vectors if needed
    #   - load content from file and generate chunks (in `utils.text` present `chunk_text` that will help do that)
    #   - generate embeddings from chunks
    #   - save (insert) embeddings and chunks to DB
    #       hint 1: embeddings should be saved as string list
    #       hint 2: embeddings string list should be casted to vector ({embeddings}::vector)
    def process_text_file(self, file_name: str, chunk_size: int, overlap: int, dimensions: int = 384,
                          truncate_table: bool = True):
        if truncate_table:
            with self._get_connection() as connection:
                with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute('truncate table vectors')
                    connection.commit()

        with open(file_name, 'r') as file:
            text = file.read()
            chunks = chunk_text(text, chunk_size, overlap)
            embeddings = self.embeddings_client.get_embeddings(chunks, dimensions)
            with self._get_connection() as connection:
                with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                    for i, chunk in enumerate(chunks):
                        cursor.execute(
                            'insert into vectors (document_name, text, embedding) VALUES (%s, %s, (%s::vector))',
                            (file_name, chunk, embeddings[i]))
                    # cursor.execute(
                    #     'insert into vectors (document_name, text, embedding) VALUES (%s, %s, (%s::vector))',
                    #     (file_name, text, embeddings))
                    # (file_name, text, [v for v in embeddings.values()]))
                    # for i, chunk in enumerate(chunks):
                    #     cursor.execute(
                    #         'insert into vectors (document_name, text, embedding) VALUES (%s, %s, (%s::vector))',
                    #         (file_name, chunk, embeddings.get(str(i), '')))

    # TODO:
    # provide method `search` that will:
    #   - apply search mode, user request, top k for search, min score threshold and dimensions
    #   - generate embeddings from user request
    #   - search in DB relevant context
    #     hint 1: to search it in DB you need to create just regular select query
    #     hint 2: Euclidean distance `<->`, Cosine distance `<=>`
    #     hint 3: You need to extract `text` from `vectors` table
    #     hint 4: You need to filter distance in WHERE clause
    #     hint 5: To get top k use `limit`
    def search(self, search_mode: SearchMode, user_request: str, top_k: int, min_score: int, dimensions: int):
        embeddings = self.embeddings_client.get_embeddings(user_request, dimensions)[0]
        distance_function = '<->' if search_mode == SearchMode.EUCLIDIAN_DISTANCE else '<=>'
        query = f"""
        SELECT text, embedding {distance_function} (%s::vector) AS distance
        FROM vectors
        WHERE embedding {distance_function} (%s::vector) <= {min_score}
        ORDER BY distance
        LIMIT {top_k}
        """
        # embeddings_list = [v for v in embeddings.values()]
        with self._get_connection() as connection:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                # cursor.execute(query, (embeddings_list, embeddings_list))
                cursor.execute(query, (embeddings, embeddings))
                data = cursor.fetchall()
                return data
                # return data[0].get('text', '')

# SELECT text, embedding <->  '[0.23, -0.45, 0.67, ..., 0.12]'::vector AS distance
# FROM microwave_data
# WHERE embedding <->  '[0.23, -0.45, 0.67, ..., 0.12]'::vector <= {score}
# ORDER BY distance
# LIMIT {top_k};
