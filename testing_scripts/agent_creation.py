from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain_community.llms import ollama

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper


llm = ollama.Ollama(
     base_url="http://127.0.0.1:11434",
    model="llama3.2" , # must match output of `ollama list   
    temperature=0)


    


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

def create_agent(cal_tool, wikipedia_tool):
    tools = [cal_tool, wikipedia_tool]

    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True
    )
# tools = [cal_tool, wikipedia_summary_tool,pdf_search_tool]  


agent = create_agent(cal_tool,wikipedia_summary_tool)

q ="What is 123 multiplied by 456 and Who is first prime minister of India"
response = agent.invoke(q)
print("Response from agent:", response)


# agent = initialize_agent(
#     tools=tools,
#     llm=llm,
#     agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#     verbose=True,
#     handle_parsing_errors=True,
# )   

# q3 = "what is the purpose of ICH S9 guideline and Who is first prime minister of India and who is the current president of France?"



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
