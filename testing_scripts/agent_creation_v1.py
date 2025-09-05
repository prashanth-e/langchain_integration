from langchain.agents import Tool

def create_retrieval_tool(retriever):
    def retriever_fn(query):
        docs = retriever.get_relevant_documents(query)
        return "\n\n".join([doc.page_content for doc in docs])

    return Tool(
        name="DocumentRetriever",
        func=retriever_fn,
        description="Useful for answering questions based on the PDF documents."
    )
