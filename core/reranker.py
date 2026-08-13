from flashrank import Ranker, RerankRequest


class CodeReranker:

    def __init__(self):

        self.ranker = Ranker()

    def rerank(
        self,
        query,
        documents,
        top_k=5
    ):

        passages = []

        for index, document in enumerate(documents):

            passages.append({
                "id": str(index),
                "text": document["content"],
                "meta": document["metadata"]
            })

        rerank_request = RerankRequest(
            query=query,
            passages=passages
        )

        results = self.ranker.rerank(
            rerank_request
        )

        final_results = []

        for result in results[:top_k]:

            final_results.append({
                "content": result["text"],
                "metadata": result["meta"]
            })

        return final_results