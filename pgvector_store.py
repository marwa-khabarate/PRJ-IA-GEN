"""Stockage vectoriel PostgreSQL avec la même interface que l'index local."""

import json
import os

import numpy as np


def vector_literal(vector):
    values = np.asarray(vector, dtype=np.float32)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Vecteur invalide.")
    return json.dumps(values.tolist(), separators=(",", ":"))


def connect():
    import psycopg

    dsn = os.environ.get("MAINTIDOC_PGVECTOR_DSN")
    if not dsn:
        raise ValueError("Définissez MAINTIDOC_PGVECTOR_DSN.")
    return psycopg.connect(dsn, connect_timeout=5)


def initialize():
    with connect() as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute("""CREATE TABLE IF NOT EXISTS maintidoc_vectors (
            index_id TEXT NOT NULL, collection TEXT NOT NULL, id TEXT NOT NULL,
            embedding vector NOT NULL, document TEXT, metadata JSONB,
            PRIMARY KEY(index_id, collection, id)
        )""")


class PGVectorCollection:
    def __init__(self, index_id, collection):
        self.index_id = index_id
        self.collection = collection

    def count(self):
        with connect() as connection:
            return connection.execute(
                "SELECT count(*) FROM maintidoc_vectors WHERE index_id = %s AND collection = %s",
                (self.index_id, self.collection),
            ).fetchone()[0]

    def upsert(self, *, ids, embeddings, documents=None, metadatas=None):
        from psycopg.types.json import Jsonb

        if documents is None:
            documents = [None] * len(ids)
        if metadatas is None:
            metadatas = [None] * len(ids)
        rows = [(self.index_id, self.collection, key, vector_literal(embedding), document, Jsonb(metadata))
                for key, embedding, document, metadata in zip(ids, embeddings, documents, metadatas, strict=True)]
        with connect() as connection, connection.cursor() as cursor:
            cursor.executemany("""INSERT INTO maintidoc_vectors
                (index_id, collection, id, embedding, document, metadata)
                VALUES (%s, %s, %s, %s::vector, %s, %s)
                ON CONFLICT (index_id, collection, id) DO UPDATE SET
                embedding = excluded.embedding, document = excluded.document, metadata = excluded.metadata""", rows)

    def query(self, *, query_embeddings, n_results, include, where=None):
        criteria = "index_id = %s AND collection = %s"
        params = [self.index_id, self.collection]
        if where:
            if len(where) != 1:
                raise ValueError("Filtre non pris en charge.")
            key, value = next(iter(where.items()))
            if key not in ("element_id", "type"):
                raise ValueError("Filtre non pris en charge.")
            if isinstance(value, dict) and set(value) == {"$in"}:
                criteria += " AND metadata->>%s = ANY(%s)"
                params.extend([key, value["$in"]])
            elif isinstance(value, str):
                criteria += " AND metadata->>%s = %s"
                params.extend([key, value])
            else:
                raise ValueError("Filtre non pris en charge.")
        output = {key: [] for key in ("ids", *include)}
        columns = {"ids": 0, "documents": 1, "metadatas": 2, "distances": 3}
        with connect() as connection:
            for embedding in query_embeddings:
                rows = connection.execute(
                    f"""SELECT id, document, metadata, embedding <=> %s::vector AS distance
                        FROM maintidoc_vectors WHERE {criteria} ORDER BY distance, id LIMIT %s""",
                    [vector_literal(embedding), *params, n_results],
                ).fetchall()
                for key, bucket in output.items():
                    bucket.append([row[columns[key]] for row in rows])
        return output
