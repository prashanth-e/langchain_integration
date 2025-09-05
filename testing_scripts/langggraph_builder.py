from typing import Literal, List, Dict, Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END
from langgraph.types import Command
from langgraph.graph.message import add_messages

from langchain_ollama import ChatOllama
from langchain_community.utilities import WikipediaAPIWrapper

from rag import build_rag_chain 
# ==== 1. Define the Graph State ====
class GraphState(TypedDict):
    messages: Annotated[List[Dict], add_messages]
    destination: Literal["pdf_agent", "wiki_agent"]

# ==== 2. Define Routing Output Structure ====
class RouteDecision(TypedDict):
    destination: Literal["pdf_agent", "wiki_agent"]

# ==== 3. Initialize LLM and Tools ====
llm = ChatOllama(model="llama3.2", temperature=0)
structured_llm = llm.with_structured_output(RouteDecision)

wiki = WikipediaAPIWrapper()
qa_chain = build_rag_chain()  # Your custom RAG chain

# ==== 4. Supervisor Node ====
def supervisor_node(state: GraphState) -> Command:
    query = state["messages"][-1].content
    
    decision = structured_llm.invoke(f"""
You are an intelligent router for a chatbot system.
Decide whether the query should be answered using:
- 'pdf_agent' if it requires knowledge from internal documents
- 'wiki_agent' if it's general world knowledge or historical facts

Query: '{query}'

Respond only with: 'pdf_agent' or 'wiki_agent'
""")
    return Command(goto=decision["destination"])

# ==== 5. PDF Agent Node ====
def pdf_agent_node(state: GraphState) -> GraphState:
    query = state["messages"][-1].content
    answer = qa_chain.invoke(query)
    state["messages"].append({"role": "assistant", "content": answer})
    return state

# ==== 6. Wikipedia Agent Node ====
def wiki_agent_node(state: GraphState) -> GraphState:
    query = state["messages"][-1].content
    answer = wiki.run(query)
    state["messages"].append({"role": "assistant", "content": answer})
    return state

# ==== 7. Build the Graph ====
graph_builder = StateGraph(GraphState)

graph_builder.add_node("supervisor", supervisor_node)
graph_builder.add_node("pdf_agent", pdf_agent_node)
graph_builder.add_node("wiki_agent", wiki_agent_node)

graph_builder.set_entry_point("supervisor")
graph_builder.add_edge("supervisor", "pdf_agent")
graph_builder.add_edge("supervisor", "wiki_agent")
graph_builder.add_edge("pdf_agent", END)
graph_builder.add_edge("wiki_agent", END)

graph = graph_builder.compile()

# ==== 8. Run the System ====
if __name__ == "__main__":
    query = "What does the document say about climate change?"
    initial_state: GraphState = {
        "messages": [{"role": "user", "content": query}],
        "destination": "pdf_agent",  # placeholder, overwritten by supervisor
    }

    result = graph.invoke(initial_state)
    print("Final Answer:\n", result["messages"][-1]["content"])


























"""22-08-2025

from typing import Literal, TypedDict,List,Dict,Annotated
from langchain.chat_models import ChatOpenAI
from langchain.utilities import WikipediaAPIWrapper
from langgraph.graph import StateGraph, END, START
from langgraph.types import Command
from langgraph.graph.message import add_messages

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_ollama import ChatOllama

from rag import build_rag_chain

qa_chain = build_rag_chain()
# ==== 1. Initialize LLM ====
llm = ChatOllama(model="llama3.2", temperature=0)


# ==== 2. Define PDF Agent Node ====
def pdf_agent_node(state):
    query = state["messages"][-1]["content"]
    answer = qa_chain.invoke(query)  # Run your RAG pipeline
    state["messages"].append({"role": "assistant", "content": answer})
    return state

# ==== 3. Wikipedia Agent Function ====
wiki = WikipediaAPIWrapper()

def wiki_agent_node(state):
    query = state["messages"][-1]["content"]
    answer = wiki.run(query)
    state["messages"].append({"role": "assistant", "content": answer})
    return state

class GraphState(TypedDict):
    messages: Annotated[List[Dict], add_messages]  # This enables message passing
    destination: Literal["pdf_agent", "wiki_agent"]


structured_llm = llm.with_structured_output(GraphState)

def supervisor_node(state) -> Command:
    query = state["messages"][-1]["content"]
    decision = structured_llm.invoke(f
You are an intelligent router for a chatbot system.
Decide whether the query should be answered using:
- 'pdf_agent' if it requires knowledge from internal documents
- 'wiki_agent' if it's general world knowledge or historical facts

Query: '{query}'
Only respond with 'pdf_agent' or 'wiki_agent' as destination.
)

    return Command(goto=decision["destination"])

# ==== 5. Build the LangGraph ====
builder = StateGraph(GraphState)

builder.add_node("supervisor", supervisor_node)
builder.add_node("pdf_agent", pdf_agent_node)
builder.add_node("wiki_agent", wiki_agent_node)

builder.set_entry_point("supervisor")
builder.add_edge("supervisor", "pdf_agent")
builder.add_edge("supervisor", "wiki_agent")
builder.add_edge("pdf_agent", END)
builder.add_edge("wiki_agent", END)

graph = builder.compile()

# ==== 6. Run the System ====
if __name__ == "__main__":
    query = "What does the document say about climate change?"
    state = {"messages": [{"role": "user", "content": query}]}
    result = graph.invoke(state)

    print("Final Answer:\n", result["messages"][-1]["content"])


"""






# from langgraph.graph import StateGraph, START , END

# from langgraph.graph.message import add_messages
# from typing import Annotated
# from typing_extensions import TypedDict


# from utils import get_llm

# class GraphState(TypedDict):
#     messages: Annotated[list,add_messages]


# # Initialize your LLM
# llm = get_llm()

# graph_builder = StateGraph(GraphState)

# def chatbot(state:GraphState):
#     return {"messages":llm.invoke(state['messages'])}


# graph_builder.add_node("chatbot",chatbot)
# graph_builder.add_edge(START,"chatbot")
# graph_builder.add_edge("chatbot",END)

# graph = graph_builder.compile()

# # while True:
# #     user_input = input("User: ")
# #     if user_input.lower() in ['quit','q']:
# #         print("Good Bye")
# #         break
# #     for event in graph.stream({'messages':("user",user_input)}):
# #         print(event.values())
# #         for value in event.values():
# #             print(value['messages'])
# #             print("Assistant:", value['messages'])










# # from langgraph.prebuilt import create_react_agent

# # def get_weather(city: str) -> str:  
# #     """Get weather for a given city."""
# #     return f"It's always sunny in {city}!"

# # agent = create_react_agent(
# #     model=llm,  
# #     tools=[get_weather],  
# #     prompt="You are a helpful assistant"  
# # )

# # # Run the agent
# # agent.invoke(
# #     {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
# # )

# from langgraph.prebuilt import create_react_agent
# from langchain_ollama import ChatOllama
# from langchain_core.tools import tool

# # Ensure your Ollama server is running and you have llama3.2 pulled
# # For example, in your terminal, run: ollama serve
# # Then: ollama pull llama3.2

# # Define your tool as a function with a docstring for create_react_agent to interpret
# @tool
# def get_weather(city: str) -> str:  
#     """Get the current weather for a given city."""
#     # This is a simplified example. In a real-world scenario, you'd
#     # replace this with an actual API call to a weather service.
#     if city.lower() == "sf":
#         return "It's a beautiful 70°F and sunny in San Francisco!"
#     else:
#         return f"Weather data not available for {city} at the moment."

# # Initialize ChatOllama with the llama3.2 model
# llm = ChatOllama(model="llama3.2", temperature=0)

# # Create the React agent
# # The create_react_agent function handles the binding of tools internally
# # with ChatOllama, which is compatible with OpenAI's tool-calling specification.
# agent = create_react_agent(
#     model=llm,  
#     tools=[get_weather],  
#     prompt="You are a helpful assistant"  
# )

# # Run the agent
# inputs = {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
# # The agent will use the get_weather tool to answer the question
# result = agent.invoke(inputs)

# # Accessing the agent's response
# # In a ReAct agent, the response will be a sequence of messages
# # reflecting the agent's thoughts, actions, observations, and final answer.
# print(result)

# # Example for another city
# inputs_unknown = {"messages": [{"role": "user", "content": "What's the weather like in London?"}]}
# result_unknown = agent.invoke(inputs_unknown)
# print(result_unknown)









# # # Node function that calls the LLM
# # def call_llm(state: GraphState) -> GraphState:
# #     messages = state["messages"]
# #     response = llm.invoke(messages)
# #     messages.append(response)
# #     return {"messages": messages}



# # builder = StateGraph(GraphState)

# # # Add node
# # builder.add_node("llm_node", call_llm)

# # # Set entry point
# # builder.set_entry_point("llm_node")

# # # Set transition
# # builder.add_edge("llm_node", END)

# # # Compile
# # graph = builder.compile()


# # from langchain.schema import HumanMessage

# # # Start state with user input

# # initial_state = {"messages": [HumanMessage(content="What is AI?")]}


# # # Run the graph
# # final_state = graph.invoke(initial_state)

# # for msg in final_state["messages"]:
# #     if isinstance(msg, BaseMessage):
# #         print(f"{msg.__class__.__name__.upper()}: {msg.content}")
# #     else:
# #         print(f"UNKNOWN: {msg}")
