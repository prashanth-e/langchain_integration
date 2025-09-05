from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

from utils import get_llm


wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(),top_k_results=1, doc_content_chars_max=200)

wiki_tool = Tool(
    name = "Wikipedia",
    func = wiki.run,
    description="Answer general knowledge questions using Wikipedia. Input: a question or query.")
    
    # "Use this tool to answer questions based on Wikipedia. Input should be a question or a query related to general knowledge. Example: 'What is the capital of France?'. This tool will search Wikipedia and return a summary of the relevant information. It can also be used to summarize documents by providing a query like 'summarize the document about climate change.'\n\n")
tools=[wiki_tool]
# Initialize the agent with both tools



agent =  initialize_agent(
        tools=tools,
        llm=get_llm(),
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, 
        verbose=True,
        handle_parsing_errors=True
    )

if __name__ == "__main__":
    try:
        print("Execution started...")
        
        query = "What is Asthma? Also, What is Cancer?"
        print("Query:", query)
        
        try:
            response = agent.invoke(query)
            print("\nAnswer from the response:", response)
        except Exception as e:
            print("\n[Error]", e)

        print("\n\nExecution ended.")
    except Exception as e:
        print("An error occurred:", str(e))
        raise e