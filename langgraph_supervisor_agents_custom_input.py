from typing import TypedDict, List,Annotated,Dict

from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage

from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

from langchain_ollama import ChatOllama


from langgraph.graph import START,StateGraph,END,MessagesState

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun


llm = ChatOllama(model = "llama3.2",temperature=0.7)

from rag import build_rag_chain  
qa_chain = build_rag_chain()

wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=300)

wiki_tool = WikipediaQueryRun(api_wrapper=wiki_wrapper)

class AgentState(TypedDict):
    messages: Annotated[List[Dict], add_messages]
    user_name : str
    next : str

def rag_pdf_qa(state : AgentState) :
    """Answer questions using internal PDF documents."""
    query = state['messages']
    answer = qa_chain.invoke(query) 
    return answer['result']

pdf_assistant = create_react_agent(
    model=llm,
    tools=[rag_pdf_qa],
    state_schema = AgentState,
    prompt="You are a helpful assistant that answers user questions based only on internal company PDF documents. Do not answer general questions unless explicitly mentioned in the documents.",    
    name="pdf_assistant"
)


wiki_assistant = create_react_agent(
    model=llm,
    tools=[wiki_tool],
    prompt="You are a knowledgeable assistant who answers user questions by retrieving short, relevant summaries from Wikipedia. Only use information you find there.",
    name="wiki_assistant"
 
)



supervisor = create_supervisor(
    agents=[wiki_assistant,pdf_assistant],
    model=llm,
    prompt=("You manage two assistants:\n"
    "- The `pdf_assistant` only answers questions based on internal PDF documents.\n"
    "- The `wiki_assistant` answers general knowledge questions using Wikipedia.\n\n"
    "Route the user query to the appropriate assistant based on its nature:\n"
    "- If the question is about internal documents, use `pdf_assistant`.\n"
    "- If the question is about general world knowledge, use `wiki_assistant`.\n"
    "- If it's unclear, choose the best one or ask the user to clarify.")
    )

#from langgraph.graph import END

# Define the multi-agent supervisor graph
supervisor = (
    StateGraph(MessagesState)
    .add_node(supervisor, destinations=("pdf_assistant", "wiki_assistant", END))
    .add_node(pdf_assistant)
    .add_node(wiki_assistant)
    .add_edge(START, "supervisor")
    # always return back to the supervisor
    .add_edge("wiki_assistant", "supervisor")
    .add_edge("pdf_assistant", "supervisor")
    .compile()
)
# print(type(supervisor))
# print(type(pdf_assistant))
# print(type(wiki_assistant))
# workflow = StateGraph(AgentState)
# workflow.add_node("supervisor",supervisor)
# workflow.add_node("pdf_assistant",pdf_assistant)
# workflow.add_node("wiki_assistant",wiki_assistant)

# workflow.add_edge(START,"supervisor")


# # Define conditional edges based on the supervisor's output
# workflow.add_conditional_edges("supervisor", lambda state: state["next"])

# # Let each worker agent hand back control to the supervisor
# workflow.add_edge("pdf_assistant", "supervisor")
# workflow.add_edge("wiki_assistant", "supervisor")

# workflow.add_edge("supervisor", END)
# # Compile the graph
# app = workflow.compile()

response = supervisor.invoke({
    "messages": [{"role": "user", "content": "Are genotoxicity studies required under ICH S9 for anticancer drugs intended for patients with advanced cancer?"}],
    "user_name": "Alice",
    "next": ""  # Supervisor will decide this dynamically
})

print(response)
# for r in response:
#     r.pretty_print()

# custom_data = {"messages": [{"role": "user", "content": "Who is Sam Altman"}], "user_name": "ALice grace!!"}

# for step in app.stream(custom_data):
#     node_name, node_output = next(iter(step.items()))
#     print(f"--- Executing: {node_name} ---")
#     print(node_output)

# # See the final state
# print("\n--- Final State ---")
# print(app.invoke(custom_data))