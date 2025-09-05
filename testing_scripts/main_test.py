
from datetime import datetime

# from rag_agent_langchain import rag_pipeline
from testing_scripts.rag_pipeline import load_and_split_pdf, create_embeddings, load_or_create_vector_store, retrieve_documents

# rag_agent_langchain\rag_pipeline.py
from testing_scripts.langchain_llm_integration import qa_chain_from_llm_and_retriever,create_agent


doc_path = f"./docs/S9_Guideline.pdf"

if __name__ == "__main__":
    try:
        print("Execution started...", datetime.now())
        splits = load_and_split_pdf(doc_path)

        print("PDF loaded and split successfully.")

        # Create embeddings
        embeddings = create_embeddings()
        print("Embeddings created successfully.")

        # Load or create vector store
        vectorstore = load_or_create_vector_store(splits, embeddings)
        print("Vector store loaded or created successfully.")

        # Create a retriever from the vector store
        retriever = retrieve_documents(vectorstore)
        print("Retriever created successfully.")

        

          # Step 4: Run query
        query ="""Answer the following three questions:
            1.What is the purpose of the ICH S9 guideline?
            2.What is 123 multiplied by 456?
            """
        # response = agent.invoke(query)
        # print("\nAnswer:\n", response)
        # # Example query
        qa_chain = qa_chain_from_llm_and_retriever(retriever)
        agent = create_agent()
        # query = "Are juvenile animal studies required before including pediatric populations in anticancer drug trials under ICH S9?"
        response = agent.invoke(query)
        print("\nAnswer:\n", response)
        # # query1  = "what is the purpose of ICH S9 guideline?"

        # answer = qa_chain.invoke(query)
        # print("Question:", query)
        # print("Answer:\n", answer["result"])


        print("\n\nExecution ended.", datetime.now())
    except Exception as e:
        print("An error occurred:", str(e))
        raise e
    




from datetime import datetime

# from rag_agent_langchain import rag_pipeline
from testing_scripts.rag_pipeline import load_and_split_pdf, create_embeddings, load_or_create_vector_store, retrieve_documents

# rag_agent_langchain\rag_pipeline.py
from testing_scripts.langchain_llm_integration import qa_chain_from_llm_and_retriever,create_agent,pdf_search_tool,pdf_rag_tool


from agent_v1 import retriever_tool_from_retriever,create_wikipedia_agent,initialize_combined_agent

doc_path = f"./docs/S9_Guideline.pdf"

if __name__ == "__main__":
    try:
        print("Execution started...", datetime.now())
        splits = load_and_split_pdf(doc_path)

        print("PDF loaded and split successfully.")

        # Create embeddings
        embeddings = create_embeddings()
        print("Embeddings created successfully.")

        # Load or create vector store
        vectorstore = load_or_create_vector_store(splits, embeddings)
        print("Vector store loaded or created successfully.")

        # Create a retriever from the vector store
        retriever = retrieve_documents(vectorstore)
        print("Retriever created successfully.")

        
        """
        # response = pdf_rag_tool(retriever)
        second use case code snippets
        # Create a retrieval tool from the retriever
        # pdf_agent_tool = retriever_tool_from_retriever(retriever)

        #  # Initialize the Wikipedia Agent Tool
        # wikipedia_agent_tool = create_wikipedia_agent()
        
        #  # Combine them into a single agent
        # combined_agent = initialize_combined_agent (pdf_agent_tool, wikipedia_agent_tool)

        # try:
        #     query = "What is the purpose of ICH S9 guideline and Who is first prime minister of India?"
        #     response = combined_agent.invoke(query) #
        #     print(f"Agent Response: {response}") #
        # except Exception as e:
        #     print(f"Error: {e}")
        """
        """
        Code snippet to create an agent with the PDF search tool
        pdf_search_tool = qa_chain_from_llm_and_retriever(retriever)

    
        query ="How many pages are there in the document?"
        agent = create_agent(pdf_search_tool)

        response1 = agent.invoke(query)
        print("\nAnswer1 :\n", response1)
        # Example query
        
        
        q1 = "summarize the purpose of ICH S9 guideline"
        response2 = agent.invoke(q1)
        print("\nAnswer2:\n", response2)

        q3 =  "what is the square root of 144?"
        response3 = agent.invoke(q3)
        print("\nAnswer3:\n", response3)
        # # query1  = "what is the purpose of ICH S9 guideline?"

        # answer = qa_chain.invoke(query)
        # print("Question:", query)
        # print("Answer:\n", answer["result"])
        """

        print("\n\nExecution ended.", datetime.now())
    except Exception as e:
        print("An error occurred:", str(e))
        raise e
    
