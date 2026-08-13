from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_code_chunks(content, file_path):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=[
            "\nclass ",
            "\ndef ",
            "\nasync def ",
            "\nfunction ",
            "\n\n",
            "\n",
            " ",
            ""
        ]
    )

    chunks = splitter.split_text(content)

    documents = []

    for index, chunk in enumerate(chunks):

        documents.append({
            "content": chunk,
            "metadata": {
                "file": file_path,
                "chunk_id": index
            }
        })

    return documents