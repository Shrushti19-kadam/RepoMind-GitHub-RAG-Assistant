import faiss
import numpy as np


class FAISSVectorStore:

    def __init__(self):

        self.index = None
        self.documents = []


    def create_index(
        self,
        embeddings,
        documents
    ):

        embeddings = np.array(
            embeddings
        ).astype("float32")

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(
            dimension
        )

        self.index.add(
            embeddings
        )

        self.documents = documents


    def search(
        self,
        query_embedding,
        top_k=5
    ):

        query_embedding = np.array(
            [query_embedding]
        ).astype("float32")

        distances, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for index in indices[0]:

            if index < len(self.documents):

                results.append(
                    self.documents[index]
                )

        return results