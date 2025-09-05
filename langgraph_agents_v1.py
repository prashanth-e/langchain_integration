from typing import TypedDict, Annotated,List
from langchain_core.messages import HumanMessage

from langchain_community.llms import ollama

from langchain_ollama import ChatOllama


from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

from langgraph.graph.message import add_messages

from langgraph.graph import START,StateGraph,END
from langgraph.prebuilt import ToolNode,tools_condition

from langchain_core.tools import tool

from rag import build_rag_chain  
qa_chain = build_rag_chain()

# llm = ollama.Ollama(base_url="http://127.0.0.1:11434",
#     model="llama3.2" , # must match output of `ollama list   
#     temperature=0.7)

@tool
def rag_pdf_qa(query: str) -> str:
    """Answer questions using internal PDF documents."""
    answer = qa_chain.invoke(query) 
    return answer['result']

llm = ChatOllama(model="llama3.2", temperature=0)

wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=300)

wiki_tool = WikipediaQueryRun(api_wrapper=wiki_wrapper)

tools = [wiki_tool,rag_pdf_qa]


class AgentState(TypedDict):
    messages : Annotated[List,add_messages]
    session_id:str

graph_builder = StateGraph(AgentState)

llm_with_tools = llm.bind_tools(tools = tools)

def chatbot(state: AgentState):
    return {"messages":[llm_with_tools.invoke(state["messages"])]}


tools_node = ToolNode(tools=tools)

graph_builder.add_node("chatbot",chatbot)
graph_builder.add_edge(START,"chatbot")
graph_builder.add_node("tools",tools_node)
graph_builder.add_conditional_edges("chatbot",tools_condition)
graph_builder.add_edge("tools","chatbot")
graph_builder.add_edge("chatbot",END)

graph = graph_builder.compile()

#autogen - pending
#mlflow - wrapper  

print(graph.get_graph().draw_ascii())


mermaid_code = graph.get_graph().draw_mermaid()
print(mermaid_code)
user_input ="Are genotoxicity studies required under ICH S9 for anticancer drugs intended for patients with advanced cancer?Also, what is Asthma?"

# user_input = "summarize the pdf document and Who is first prime minister of India?"
# events = graph.stream(
#     {'messages':[("user",user_input)]},stream_mode="values"
# )

events = graph.stream(
    {'messages': [HumanMessage(content=user_input)],"session_id":"session123"},
    stream_mode="values",
)

for event in events:
    print(event['session_id'])
    event['messages'][-1].pretty_print()
    







"""
Basic Agent :

from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage

from langchain_community.llms import ollama

from langchain_ollama import ChatOllama

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

from langgraph.graph.message import add_messages

from langgraph.graph import START,StateGraph,END
# llm = ollama.Ollama(base_url="http://127.0.0.1:11434",
#     model="llama3.2" , # must match output of `ollama list   
#     temperature=0.7)

llm = ChatOllama(model="llama3.2", temperature=0)


class AgentState(TypedDict):
    user_message : HumanMessage

def first_node(state:AgentState) ->AgentState:
    response = llm.invoke(state['user_message'])

    print(f"\nAI: {response.content}")
    return state

#Building a Graph 
graph = StateGraph(AgentState)
graph.add_node("node1",first_node)
graph.add_edge(START,"node1")
graph.add_edge("node1",END)

agent = graph.compile()

# while True:
#     user_input = input("ENTER your INput: ")
#     if user_input!=exit:
#         agent.invoke({"user_message":[HumanMessage(content=user_input)]})
#     else:
#         break



"""