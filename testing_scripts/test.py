from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

docs = [
    Document(page_content="LangChain is a framework for building LLM applications."),
    Document(page_content="FAISS is a library for efficient similarity search.")
]

# Split large docs (optional)
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
splits = splitter.split_documents(docs)
print(f'Loaded {len(docs)} documents')
print(f'Split documents: {len(splits)}, {type(splits)}')    


from langchain.embeddings import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(splits, embedding_model)

# Save to disk
vectorstore.save_local("faiss_index")

# Later or elsewhere, load it:
# loaded_vectorstore = FAISS.load_local("faiss_index", embedding_model)

query = "What is FAISS?"
results = vectorstore.similarity_search(query, k=3)

for i, doc in enumerate(results):
    print(f"\nMatch {i+1}:")
    print(doc.page_content)



from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# STEP 1: Load the PDF
loader = PyPDFLoader("your_file.pdf")  # Replace with your file
documents = loader.load()

# STEP 2: Split the documents into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = splitter.split_documents(documents)

# STEP 3: Embed the chunks using HuggingFace model
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# STEP 4: Store embeddings in FAISS
vectorstore = FAISS.from_documents(splits, embedding_model)
# Optional: save FAISS index
vectorstore.save_local("faiss_index")

# STEP 5: Create a retriever
retriever = vectorstore.as_retriever(search_type="similarity", k=3)

# STEP 6: Set up Ollama LLM
llm = Ollama(model="llama3")  # or "llama3:8b" / "llama3.2" if tagged that way

# STEP 7: Create the RetrievalQA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# STEP 8: Ask a question
query = "Summarize the main topic of this PDF."
result = qa_chain(query)

# STEP 9: Print answer and sources
print("\n📘 Answer:")
print(result['result'])

print("\n📄 Source Chunks:")
for i, doc in enumerate(result["source_documents"]):
    print(f"{i+1}.", doc.page_content[:200].strip(), "...\n")



# ----------------------
# sample scipts 

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import PyMuPDFLoader

from langchain_community.vectorstores import FAISS

from langchain.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
from langchain.llms import ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
from langchain_community.document_loaders import PyMuPDFLoader

from sentence_transformers import SentenceTransformer



# ---- STEP 1: Load PDF ----
# Load the PDF document
doc_path = f"./docs/S9_Guideline.pdf"
# Load Documents
loader = PyMuPDFLoader(doc_path)
docs = loader.load()

# ---- STEP 2: Split Text into Chunks ----
# Split the text into smaller chunks for better processing
# Using RecursiveCharacterTextSplitter to handle large documents
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
splits = text_splitter.split_documents(docs)  # <class 'langchain_core.documents.base.Document'>
print(type(splits), type(splits[0]))
print(f'Loaded {len(docs)} documents')
print(f'Split documents :{len(splits)}, {type(splits)}')

# ---- STEP 3: Embed with HuggingFace ----

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ---- STEP 4: Create FAISS Vector Store ----
vectorstore = FAISS.from_documents(splits, embeddings)

# Save the vector store to disk
vectorstore.save_local("faiss_index")


# ---- STEP 5: Create a Retriever ----
retriever = vectorstore.as_retriever(search_type="similarity", k=3)
# ---- STEP 6: Create a Prompt Template ----
template = """Question: {question}  """

texts = [doc.page_content for doc in splits]  # extract the text strings

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(texts, show_progress_bar=True)

# Print the embedding of the first sentence
# print("Embedding for first sentence:", embeddings[0])
print("type of embeddings :", type(embeddings))
print("embedding shape:", embeddings.shape)
print("Length of embedding vector:", len(embeddings[0]))
# len(embeddings), len(embeddings[0])
# (5, 1536)

import faiss
# Create a FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])  # L2 distance index
index.add(embeddings)  # Add embeddings to the index    
print("FAISS index created and embeddings added.")
# Save the index to a file
faiss.write_index(index, "./FAISS/s9_guideline.index")
# Load the index from a file
# index = faiss.read_index("s9_guideline.index")    
# Check the number of vectors in the index
print("Number of vectors in the index:", index.ntotal)  
# Example query
query = "What is the purpose of the S9 Guideline?"
# Perform a search


query_embedding = model.encode([query])[0]  # Encode the query
query_embedding = query_embedding.reshape(1, -1)  # Reshape for FAISS   

ids = index.search(query_embedding, k=5)  # Search for the 5 nearest


"""
#tools.py
from langchain.tools import tool


@tool
def get_weather(city: str) -> str:
    # """
    # Returns the weather for a given city.
    # Accepts a city name and returns mock weather data.
    # """
    # city = city.lower().strip()
    
    city = city.strip().lower().replace("'", "").replace('"', "")

    print(f"[DEBUG] Raw city input: {city}")
    mock_weather_data = {
        "paris": "Sunny, 25°C",
        "london": "Cloudy, 18°C",
        "new york": "Rainy, 20°C"
    }
    return mock_weather_data.get(city, f"Sorry no data for {city}.")


# agents_creation.py
from langchain.agents import initialize_agent, AgentType
from langchain_community.llms import ollama
from langchain.agents.agent import AgentExecutor

from langchain.tools import Tool

llm = ollama.Ollama(
    base_url="http://127.0.0.1:11434",
    model="llama3.2" # must match output of `ollama list`
)

tools = [get_weather]

agent : AgentExecutor = initialize_agent (llm =llm, tools = tools,
                      agent = AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                      verbose = True)


question = "What is the weather in paris and who is the first president of India?"


response = agent.run(question)

print("\nFinal Answer:\n", response)


#prefix code snippet# agents_creation.py
# # weather_tool.py
# import requests
# from langchain.tools import tool

# from langchain_community.llms import ollama

# llm = ollama.Ollama(
#     base_url="http://127.0.0.1:11434",
#     model="llama3.2",  # must match output of `ollama list`
#     temperature=0.01 
# )


# @tool
# def get_weather(city: str) -> str:
#     """Gets the current weather for a given city."""
#     # Simulated or real API call
#     try:
#         # Simulated data (Replace with actual API if needed)
#         weather_data = {
#             "paris": "Sunny, 25°C",
#             "london": "Cloudy, 18°C",
#             "new york": "Rainy, 20°C"
#         }
#         return weather_data.get(city.lower(), f"Sorry, no data for {city}.")
#     except Exception as e:
#         return f"Error fetching weather: {str(e)}"



# from langchain.agents import initialize_agent, AgentType
# # List of tools
# tools = [get_weather]

# # Initialize the agent
# agent = initialize_agent(
#     tools=tools,
#     llm=llm,
#     agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#     verbose=True,
#     max_iterations=5,
# )

# # Ask a question
# response = agent.run("What's the weather like in paris today?")
# print(response)

# """
# from langchain.agents import initialize_agent, AgentType, Tool
# # from langchain_openai import OpenAI # Example LLM

# # Example Tools (replace with your actual tools)
# def calculate_expression(expr: str) -> str:
#     try:
#         result = eval(expr)
#         return str(result)
#     except Exception as e:
#         return f"Error: {e}"

# calc_tool = Tool(
#     name="Calculator",
#     description="Performs simple arithmetic. Input should be a valid Python expression, e.g. '2+2'.",
#     func=calculate_expression,
# )

# tools = [calc_tool]


# # Initialize the agent with max_iterations and max_execution_time
# agent = initialize_agent(
#     tools,
#     llm,
#     agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#     verbose=True
# )

# # Run the agent with a prompt
# response = agent.invoke("What is 5 + 3 * 2?")
# print(response)

# """




# from langchain_ollama import OllamaLLM
# # from langchain_ollama import OllamaLLM
# llm = OllamaLLM(
#     base_url="http://127.0.0.1:11434",
#     model="llama3.2" # must match output of `ollama list`
# )

# # response = llm.invoke("What is the capital of France?")
# # print(response)

# print("Response from Ollama:", llm.invoke("What is the capital of France?"))

"""
from langchain.agents import initialize_agent, Tool

from langchain.agents import load_tools
from langchain.agents import initialize_agent

import numexpr as ne


toolkit = load_tools(["llm-math"], llm=llm)


agent = initialize_agent(toolkit, llm, agent="zero-shot-react-description", verbose=True, return_intermediate_steps=True)
# Example usage of the agent

print(ne.evaluate("123 * 456"))
# Run the agent with a calculation query
response = agent.invoke("What is 123 multiplied by 456?")

print("Response from agent:", agent)
# response = agent.invoke({"input": "What is the capital of France?"})      
print("Response from agent:", response)


"""


from langchain_community.document_loaders import PyMuPDFLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter

# from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_huggingface import HuggingFaceEmbeddings

from datetime import datetime

from langchain_community.vectorstores import FAISS

from rag_agent_langchain.langchain_llm_integration import qa_chain_from_llm_and_retriever

import os

doc_path = f"./docs/S9_Guideline.pdf"

def load_and_split_pdf(doc_path):
    # ---- STEP 1: Load PDF and  Split Text into Chunks ----
    
    # Load the PDF document
    loader = PyMuPDFLoader(doc_path)
    docs = loader.load()
    print(f'Loaded {len(docs)} documents')
    # Split the text into smaller chunks for better processing
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=20)
    splits = text_splitter.split_documents(docs) # <class 'langchain_core.documents.base.Document'>
    print(f'Split documents :{len(splits)}, {type(splits)}')

    for i, split in enumerate(splits):
        split.metadata['chunk_id'] = i +1  
        split.metadata['fileName'] = doc_path.split('/')[-1]  
        formatted_chunk = f"{split.page_content}\nChunk ID: {split.metadata['chunk_id']}\nFile Name: {split.metadata['fileName']}"
        split.page_content = formatted_chunk  
    
    return splits

def create_embeddings():
    # ---- STEP 2: Create Embeddings ----
    embeddings1 = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={'device': "cpu"})
    print("type of embeddings :", type(embeddings1))
    
    return embeddings1


def load_or_create_vector_store(splits, embeddings1, index_path="faiss_index"):
    if os.path.exists(index_path):
        print("Loading existing FAISS index...")
        vectorstore1 = FAISS.load_local(index_path, embeddings1, allow_dangerous_deserialization=True)
    else:
        print("Creating new FAISS index...")
        vectorstore1 = FAISS.from_documents(splits, embeddings1)
        vectorstore1.save_local(index_path)

    return vectorstore1

def create_vector_store(splits):
    # ---- STEP 3: Embed with HuggingFace ----
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={'device': "cpu"})
    print("type of embeddings :", type(embeddings))

    # ---- STEP 4: Create FAISS Vector Store ----
    vectorstore = FAISS.from_documents(splits, embeddings)
    print("Vectorstore index size:", vectorstore.index.ntotal)
    print("Vectorstore index dimension:", vectorstore.index.d)

    # Save the vector store to disk
    vectorstore.save_local("faiss_index")
    
    return vectorstore

def retrieve_documents(vectorstore):
    # ---- STEP 5: Create a Retriever ----
    retriever = vectorstore.as_retriever(search_type="similarity")
    
    return retriever


if __name__ == "__main__":
    try:
        print("Execution started...", datetime.now())
        splits=load_and_split_pdf(doc_path)
        print("PDF loaded and split successfully.")

        # vectorstore = create_vector_store(splits)
        print("Vector store created successfully.")
        
        # retriever = retrieve_documents(vectorstore)
        embeddings1 = create_embeddings()
        print("Embeddings created successfully.")
        vectorstore1 = load_or_create_vector_store(splits, embeddings1)
        print("Vector store loaded or created successfully.")
        retriever1 = vectorstore1.as_retriever(search_type="similarity")

        qa_chain = qa_chain_from_llm_and_retriever(retriever1)

        query = "Are juvenile animal studies required before including pediatric populations in anticancer drug trials under ICH S9?"
        
        # query ="summarize the book"
        answer = qa_chain.invoke(query)
        
        # query1  = "what is the purpose of ICH S9 guideline?"

        print("Question:", query)
        print("Answer:\n", answer["result"])

        # # Optionally print sources used
        # for doc in answer["source_documents"]:

        #     print(f"Source: [{doc.metadata.get('source').split('/')[-1]}-{doc.metadata.get('chunk_number')}]")

        print("\nExecution completed successfully.", datetime.now())
    except Exception as e:
        print(f"An error occurred: {e}")    

        #chunking strt
        #retrviever chunk number
        #

        from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain_community.llms import ollama

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

from langchain_llm_integration import  llm, custom_prompt

from langchain.chains import RetrievalQA

# llm = ollama.Ollama(
#      base_url="http://127.0.0.1:11434",
#     model="llama3.2" , # must match output of `ollama list   
#     temperature=1)
def qa_chain_from_llm_and_retriever(retriever):
    qa_chain =  RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff" ,
        chain_type_kwargs={"prompt": custom_prompt},
        return_source_documents=True   )
    

    def ask_pdf(query: str) -> str:
        result = qa_chain.run(query)
        if not result or result.strip() == "":
            return "No relevant information found in the PDF."
        return result

    return Tool(
        name="ask_pdf",
        func=ask_pdf,
        description="Use this tool to answer questions from uploaded PDF documents."
    )

    # return qa_chain


    


def calcute_expression(expression: str) -> str:
    """Calculates the result of a mathematical expression."""
    try:
        return f"The result of {str(eval(expression))}"
    except Exception as e:
        return f"Error calculating expression: {str(e)}"
    

def get_wikipedia_summary(query: str) -> str:
    """Fetches a summary from Wikipedia for the given query."""
    try:
        # Create a Wikipedia API wrapper
        wikipedia_api_wrapper = WikipediaAPIWrapper(doc_content_chars_max=500, top_k_results=1)
        wikipedia_tool = WikipediaQueryRun(api_wrapper=wikipedia_api_wrapper)
        return wikipedia_tool.run(query)
    except Exception as e:
        return f"Error fetching Wikipedia summary: {str(e)}"
 
cal_tool = Tool(
    name="calculator_tool",  
    func=calcute_expression,
    description="Calculates the result of a mathematical expression. Input should be a valid Python expression, e.g. '2+2'."
)

wikipedia_summary_tool = Tool(
    name="wikipedia_summary_tool",  
    func=get_wikipedia_summary,
    description="Fetches a summary from Wikipedia for the given query. Input should be a search query, e.g. 'What is the capital of France?'."
)

pdf_search_tool = Tool(
    name="PDF_QA",
    func=qa_chain_from_llm_and_retriever,
    description="Useful for answering questions based on the content of a PDF document. Input should be a question related to the PDF content."
)


def create_agent(pdf_tool, wikipedia_tool):
    tools = [pdf_tool, wikipedia_tool]

    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True
    )
# tools = [cal_tool, wikipedia_summary_tool,pdf_search_tool]  

# agent = initialize_agent(
#     tools=tools,
#     llm=llm,
#     agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#     verbose=True,
#     handle_parsing_errors=True,
# )   

# q3 = "what is the purpose of ICH S9 guideline and Who is first prime minister of India and who is the current president of France?"
# # q ="What is 123 multiplied by 456 and Who is first prime minister of India"
# print(agent.invoke(q3))


# question = "What is LangChain and who created it?"

# response = agent.run(question)

# print(response)

# from langchain.tools import Tool

# def ask_pdf(query: str) -> str:
#     result = qa_chain.run(query)  # qa_chain is your RetrievalQA object
#     if not result or result.strip() == "":
#         return "No relevant information found in the PDF."
#     return result

# pdf_tool = Tool(
#     name="ask_pdf",
#     func=ask_pdf,
#     description="Use this to answer questions from the uploaded PDF documents."
# )

# langchain_llm_integration.py
from langchain.chains import RetrievalQA

from langchain_community.llms import ollama

from langchain.prompts import PromptTemplate


from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain_community.llms import ollama

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
llm = ollama.Ollama(
     base_url="http://127.0.0.1:11434",
    model="llama3.2" , # must match output of `ollama list   
    temperature=1)


template = """You are a helpful assistant. Use the provided context and chat history to answer the question.
                        Consider Chat History before answering the question, get only chat history related answers from context.
                        Each piece of context starts with its fileName 
                        Each piece of context contains chunk_id in square brackets after the fileName.
                        Cite the source of **each distinct fact** using the fileName and chunk_id reference in square brackets (e.g., [filename.pdf-0]).
 
                        If multiple facts come from different chunks, cite each one separately in the answer.
                        Do not return in markdown format. Return plain string.
                        Strictly Answer should be returned based on the context provided. If not present return as Context not available.
 
 
                        Context:
                        {context}
 
                        Question:
                        {question}
 
                        Answer with inline citations:"""



custom_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=template)



def qa_chain_from_llm_and_retriever(retriever):
    qa_chain =  RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff" ,
        chain_type_kwargs={"prompt": custom_prompt},
        return_source_documents=True   )
    
    
def_pdf_rag_tool(retriever):
    qa_chain = qa_chain_from_llm_and_retriever(retriever)
    pdf_search_tool = Tool(
            name="PDF_QA",
            func=lambda query: qa_chain.invoke({"query": query}),
            description="Useful for answering questions based on the content of a PDF document. Input should be a question related to the PDF content."
        )

    return pdf_search_tool

def calcute_expression(expression: str) -> str:
    """Calculates the result of a mathematical expression."""
    try:
        return f"The result of {str(eval(expression))}"
    except Exception as e:
        return f"Error calculating expression: {str(e)}"
    
cal_tool = Tool(
    name="calculator_tool",  
    func=calcute_expression,
    description="Calculates the result of a mathematical expression. Input should be a valid Python expression, e.g. '2+2'."
)



# tools = [cal_tool,]
def create_agent(pdf_tool):
    tools = [cal_tool,pdf_tool]

    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True
    )

from ipython.display import display, Image
try:
    display(Image(graph.get_graph().draw_mermaid.png()))
except Exception as e:
    pass

class PersonalDictionary(TypedDict):
    name : str
    age : int
    is_student : bool

our_person : PersonalDictionary={"name":"Prashanth","age":25,"is_student":True}

print(our_person, type(our_person))


    # graph.add_conditional_edges("context_builder", context_route, {
    #     "rephrase_query": "rephrase_query",
    #     "llm_answer": "llm_answer"

    """


class AgentState(TypedDict):
    query: str
    agent_selected: Optional[Literal["math", "code"]]  # decided by supervisor
    result: Optional[str]


import re

def math_agent(state: AgentState) -> AgentState:
    query = state["query"]
    
    # Very basic parsing of numbers in the query
    numbers = list(map(int, re.findall(r"\d+", query)))
    
    if "sum" in query or "add" in query:
        result = sum(numbers)
    elif "multiply" in query:
        result = 1
        for num in numbers:
            result *= num
    else:
        result = "Sorry, I couldn't understand the operation."
    
    return {
        **state,
        "result": f"🧮 MathAgent: The result is {result}"
    }


def code_agent(state: AgentState) -> AgentState:
    query = state["query"].lower()

    if "reverse" in query and "string" in query:
        code = """
def reverse_string(s):
    return s[::-1]

# Example usage:
print(reverse_string("hello"))
"""
    else:
        code = "# CodeAgent couldn't understand the request."

    return {
        **state,
        "result": f"💻 CodeAgent generated the following code:\n{code}"
    }

def supervisor(state: AgentState) -> AgentState:
    query = state["query"].lower()
    if any(kw in query for kw in ["calculate", "number", "math", "sum", "add", "multiply"]):
        agent = "math"
    else:
        agent = "code"
    
    return {**state, "agent_selected": agent}

builder = StateGraph(AgentState)

# Add nodes
builder.add_node("supervisor", supervisor)
builder.add_node("math", math_agent)
builder.add_node("code", code_agent)

# Set edges
builder.set_entry_point("supervisor")
builder.add_conditional_edges(
    "supervisor",
    lambda state: state["agent_selected"],
    {
        "math": "math",
        "code": "code"
    }
)

builder.add_edge("math", END)
builder.add_edge("code", END)

# Compile graph
graph = builder.compile()


query = input("Enter your query: ")
initial_state = {
    "query": query,
    "agent_selected": None,
    "result": None,
}

final_state = graph.invoke(initial_state)
print("\n✅ Final Result:", final_state["result"])


from langchain_openai import ChatOpenAI

from langgraph_supervisor import create_supervisor
from langgraph.prebuilt import create_react_agent

# Create specialized agents

def add(a: float, b: float) -> float:
    '''Add two numbers.'''
    return a + b

def web_search(query: str) -> str:
    '''Search the web for information.'''
    return 'Here are the headcounts for each of the FAANG companies in 2024...'

math_agent = create_react_agent(
    model="openai:gpt-4o",
    tools=[add],
    name="math_expert",
)

research_agent = create_react_agent(
    model="openai:gpt-4o",
    tools=[web_search],
    name="research_expert",
)

# Create supervisor workflow
workflow = create_supervisor(
    [research_agent, math_agent],
    model=ChatOpenAI(model="gpt-4o"),
)

# Compile and run
app = workflow.compile()
result = app.invoke({
    "messages": [
        {
            "role": "user",
            "content": "what's the combined headcount of the FAANG companies in 2024?"
        }
    ]
})