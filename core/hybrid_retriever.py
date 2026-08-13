import re

from rank_bm25 import BM25Okapi


class HybridRetriever:

    def __init__(
        self,
        embedding_model,
        vector_store,
        documents
    ):

        self.embedding_model = (
            embedding_model
        )

        self.vector_store = (
            vector_store
        )

        self.documents = documents

        # Create BM25 index
        tokenized_documents = [
            self.tokenize(
                document["content"]
            )
            for document in documents
        ]

        self.bm25 = BM25Okapi(
            tokenized_documents
        )


    # ==================================
    # Tokenizer
    # ==================================

    def tokenize(self, text):

        return re.findall(
            r"[A-Za-z_][A-Za-z0-9_]*|\d+",
            text.lower()
        )


    # ==================================
    # Hybrid Search
    # ==================================

    def search(
        self,
        query,
        top_k=5
    ):

        # --------------------------------
        # 1. Semantic Search
        # --------------------------------

        query_embedding = (
            self.embedding_model
            .model
            .encode(query)
        )

        semantic_results = (
            self.vector_store.search(
                query_embedding,
                top_k=10
            )
        )


        # --------------------------------
        # 2. Keyword Search - BM25
        # --------------------------------

        query_tokens = self.tokenize(
            query
        )

        bm25_scores = self.bm25.get_scores(
            query_tokens
        )


        keyword_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:10]


        # --------------------------------
        # 3. Reciprocal Rank Fusion
        # --------------------------------

        scores = {}

        # Semantic ranking
        for rank, document in enumerate(
            semantic_results
        ):

            document_id = (
                self.get_document_id(
                    document
                )
            )

            scores[document_id] = (
                scores.get(document_id, 0)
                + 1 / (60 + rank + 1)
            )


        # Keyword ranking
        for rank, index in enumerate(
            keyword_indices
        ):

            document = self.documents[index]

            document_id = (
                self.get_document_id(
                    document
                )
            )

            scores[document_id] = (
                scores.get(document_id, 0)
                + 1 / (60 + rank + 1)
            )


        # --------------------------------
        # 4. Sort Combined Results
        # --------------------------------

        ranked_ids = sorted(
            scores,
            key=scores.get,
            reverse=True
        )


        # --------------------------------
        # 5. Return Best Results
        # --------------------------------

        results = []

        for document_id in ranked_ids:

            for document in self.documents:

                if (
                    self.get_document_id(
                        document
                    )
                    == document_id
                ):

                    results.append(
                        document
                    )

                    break

            if len(results) >= top_k:
                break


        return results


    # ==================================
    # Unique Document ID
    # ==================================

    def get_document_id(
        self,
        document
    ):

        return (
            f"{document['metadata']['file']}"
            f"::"
            f"{document['metadata']['chunk_id']}"
        )