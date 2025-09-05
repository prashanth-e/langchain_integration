from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool 
from langchain_community.llms import ollama

from langchain_community.tools import DuckDuckGoSearchRun


from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

llm = ollama.Ollama(
     base_url="http://127.0.0.1:11434",
    model="llama3.2" , # must match output of `ollama list   
    temperature=1)


def calcute_expression(expression: str) -> str:
    """Calculates the result of a mathematical expression."""
    try:
        
        return f"The result of {str(eval(expression))}"
    except Exception as e:
        return f"Error calculating expression: {str(e)}"

# search = DuckDuckGoSearchRun()



def get_wikipedia_summary(query: str) -> str:
    """Fetches a summary from Wikipedia for the given query."""
    try:
        # Create a Wikipedia API wrapper
        wikipedia_api_wrapper = WikipediaAPIWrapper(doc_content_chars_max=500,top_k_results=1)
        wikipedia_tool = WikipediaQueryRun(api_wrapper=wikipedia_api_wrapper)
        return wikipedia_tool.run(query)
        # return WikipediaQueryRun(api_wrapper=wikipedia_api_wrapper)
    except Exception as e:
        return f"Error fetching Wikipedia summary: {str(e)}"

wikipedia_summary_tool = Tool(
    name="wikipedia_summary_tool",  
    func=get_wikipedia_summary,
    description="Fetches a summary from Wikipedia for the given query. Input should be a search query, e.g. 'What is the capital of France?'."
)

# search_tool = Tool(name = "searchtool",
#                    func=search.run,
#                    description="Useful for answering questions about current events or finding information not contained in the knowledge base. Input should be a search query, e.g. 'What is the capital of France?'.")

cal_tool = Tool(name="calculatortool",
                func = calcute_expression,
                description="Calculates the result of a mathematical expression. Input should be a valid Python expression, e.g. '2+2'.")


tools = [cal_tool,wikipedia_summary_tool]

agent = initialize_agent(
    tools=tools,    
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
     handle_parsing_errors=True )


# Example usage of the agent
q1= "What is 123 multiplied by 456?"
q2 = "What is the population of India dividedb by the population of China?"
q3 = "Who is the first prime minister of India and who is the current president of France?"
response = agent.invoke(q3)      
print("Response from agent:", response)
