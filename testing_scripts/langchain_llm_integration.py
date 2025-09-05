# langchain_llm_integration.py
from langchain.chains import RetrievalQA

from langchain_community.llms import ollama

from langchain.prompts import PromptTemplate


from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain_community.llms import ollama

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

from langchain.vectorstores import FAISS

from utils import get_llm,custom_prompt

vectorstore = FAISS.load_local("faiss_index", "sentence-transformers/all-MiniLM-L6-v2", allow_dangerous_deserialization=True)


def pdf_retriver(vectorstore,query):
    docs = vectorstore.similarity_search(query, k = 1)

    return "\n".join([d.page_content for  d in docs])



def get_wikipedia_summary(query: str) -> str:
    """Fetches a summary from Wikipedia for the given query."""
    try:
        # Create a Wikipedia API wrapper
        wikipedia_api_wrapper = WikipediaAPIWrapper(doc_content_chars_max=500, top_k_results=1)
        wikipedia_tool = WikipediaQueryRun(api_wrapper=wikipedia_api_wrapper)
        return wikipedia_tool.run(query)
    except Exception as e:
        return f"Error fetching Wikipedia summary: {str(e)}"
 

pdf_search_tool = Tool(
        name="PDF_QA",
        func=pdf_retriver,
        description="Useful for answering questions based on the content of a PDF document. Input should be a question related to the PDF content."
    )

wikipedia_summary_tool = Tool(
    name="wikipedia_summary_tool",  
    func=get_wikipedia_summary,
    description="Fetches a summary from Wikipedia for the given query. Input should be a search query, e.g. 'What is the capital of France?'."
)


tools = [pdf_search_tool,wikipedia_summary_tool]


agent = initialize_agent(
        tools=tools,
        llm=get_llm(),
        agents = AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose = True
)

query= "what is the purpose of ICH S9 guideline and Who is first prime minister of India and who is the current president of France?"

response = agent.invoke(query)

print("response :", response)

def qa_chain_from_llm_and_retriever(retriever):
    qa_chain =  RetrievalQA.from_chain_type(
        llm=get_llm(),
        retriever=retriever,
        chain_type="stuff" ,
        chain_type_kwargs={"prompt": custom_prompt},
        return_source_documents=True   )
    return qa_chain

"""

18-08-2025



    
def pdf_rag_tool(retriever,query):

    qa_chain = qa_chain_from_llm_and_retriever(retriever)
    return qa_chain.invoke(query)


def calcute_expression(expression: str) -> str:
    "Calculates the result of a mathematical expression."
    try:
        return f"The result of {str(eval(expression))}"
    except Exception as e:
        return f"Error calculating expression: {str(e)}"
    
cal_tool = Tool(
    name="calculator_tool",  
    func=calcute_expression,
    description="Calculates the result of a mathematical expression. Input should be a valid Python expression, e.g. '2+2'."
)


tools =[cal_tool,pdf_search_tool]
# tools = [cal_tool,]
def create_agent():
    # tools = [cal_tool,pdf_tool]

    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True
    )

    """