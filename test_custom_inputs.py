

from langgraph.graph import START,StateGraph,END
from langgraph.graph.message import add_messages

from typing import List,Dict,Annotated,TypedDict,Optional,Literal
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage,BaseMessage

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

from langgraph.prebuilt.chat_agent_executor import AgentState

from langchain_ollama import ChatOllama

from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

from langgraph.runtime import Runtime
llm = ChatOllama(model = "llama3.2",temperature=0.7)


from rag import build_rag_chain  
qa_chain = build_rag_chain()
# Enter your query: Write a Python function to reverse a string.
# Enter your query: What is the sum of 10 and 5?

class AgentState(TypedDict):
    messages:Annotated[List[Dict], add_messages]
    user_name : str


def get_wikipedia_summary(query: str) -> str:
    """Fetches a summary from Wikipedia for the given query."""
    try:
        # Create a Wikipedia API wrapper
        wikipedia_api_wrapper = WikipediaAPIWrapper(doc_content_chars_max=300, top_k_results=1)
        wikipedia_tool = WikipediaQueryRun(api_wrapper=wikipedia_api_wrapper)
        return wikipedia_tool.run(query)
    except Exception as e:
        return f"Error fetching Wikipedia summary: {str(e)}"


def rag_pdf_qa(state : AgentState) :
    """Answer questions using internal PDF documents."""
    query = state['messages']
    user_name = state['user_name']
    answer = qa_chain.invoke(query) 
    print(f"[PDF Tool] User: {user_name}")
    # return f"{user_name}, here is the answer from PDF docs: {answer['result']}"
    return {
        "messages":answer['result'],
        "user_name":user_name
    }
pdf_assistant = create_react_agent(
    model=llm,
    tools=[rag_pdf_qa],
    prompt="You are a helpful assistant that answers user questions based only on internal company PDF documents. Do not answer general questions unless explicitly mentioned in the documents.",    
    name="pdf_assistant"
)


wiki_assistant = create_react_agent(
    model=llm,
    tools=[get_wikipedia_summary],
    prompt="You are a knowledgeable assistant who answers user questions by retrieving short, relevant summaries from Wikipedia. Only use information you find there.",
    name="wiki_assistant"
)

supervisor_agent = create_supervisor(
    agents=[wiki_assistant,pdf_assistant],
    model=llm,
    prompt=(
    "You manage two assistants:\n"
    "- The `pdf_assistant` only answers questions based on internal PDF documents.\n"
    "- The `wiki_assistant` answers general knowledge questions using Wikipedia.\n\n"
    "Route the user query to the appropriate assistant based on its nature:\n"
    "- If the question is about internal documents, use `pdf_assistant`.\n"
    "- If the question is about general world knowledge, use `wiki_assistant`.\n"
    "- If it's unclear, choose the best one or ask the user to clarify."
  
)
).compile()

# print(supervisor.get_graph().draw_ascii())


# mermaid_code = supervisor.get_graph().draw_mermaid()
# print(mermaid_code)

response = supervisor_agent.invoke({"messages": [{"role": "user", "content": "Are genotoxicity studies required under ICH S9 for anticancer drugs intended for patients with advanced cancer?"}],"user_name":"user_1234"},
)


print("Response for username:", response.get('user_name', 'unknown'))

print("Messages:")
for msg in response.get("messages", []):
    print(f"{msg.type}: {msg.content}")


# print("Response for an username :", response['user_name'])
# print(response)
# for r in response:
    # print(r)
# print(response)
# for chunk in supervisor.stream(
#     # {
#         # # "messages": [
#         # #     {
#         # #         "role": "user",
#         # #         "content": "Are genotoxicity studies required under ICH S9 for anticancer drugs intended for patients with advanced cancer?"
#         # #     }
#         # ],
#         # "session_id": "session_abc123"
#     # }
#      {"messages": [{"role": "user", "content": "Hello"}], "user_name": "Alice"}
# ):  
#     print(f"chunk data: {chunk}")
#     for agent_name, agent_data in chunk.items():
#         if not agent_data or not isinstance(agent_data, dict):
#             continue
#         print("Session ID Value :", agent_data.get("user_name", []))
#         messages = agent_data.get("messages", [])
#         for msg in messages:
#             # Only print the message content
#             try:
#                 msg.pretty_print()
#                 # print(f"[{agent_name}] -> {msg.content}")
#             except AttributeError:
#                 print(f"[{agent_name}] -> (Invalid message structure): {msg}")



# class AgentState(TypedDict):
#     messages : List[BaseMessage]
   
# class Context(TypedDict):
#     r: float

# graph = StateGraph(state_schema=AgentState, context_schema=Context)