
from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

from rag import build_rag_chain

from utils import get_llm

qa_chain= build_rag_chain()


pdf_search_tool = Tool(
        name="PDF_QA",
        func=qa_chain.invoke,
        description="Use this tool to Answer questions based on the content of a PDF. Input: a question about the PDF.")
# description="Use this tool to answer questions based on the content of a PDF document. Input should be a question related to the PDF content. Example: 'What are the key findings in the document?'. ")

wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(),top_k_results=1, doc_content_chars_max=200)

wiki_tool = Tool(
    name = "Wikipedia",
    func = wiki.run,
    description="Answer general knowledge questions using Wikipedia. Input: a question or query.")
    
    # "Use this tool to answer questions based on Wikipedia. Input should be a question or a query related to general knowledge. Example: 'What is the capital of France?'. This tool will search Wikipedia and return a summary of the relevant information. It can also be used to summarize documents by providing a query like 'summarize the document about climate change.'\n\n")

# Initialize the agent with both tools
def supervisor_agent(tools=[pdf_search_tool, wiki_tool]):
    return initialize_agent(
        tools=tools,
        llm=get_llm(),
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, 
        verbose=True,
        handle_parsing_errors=True
    )

