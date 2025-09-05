

from typing import List, Optional
from pydantic import BaseModel

class Message(BaseModel):
    role: str  # 'user' or 'assistant'
    content: str

class CustomState(BaseModel):
    messages: List[Message]
    user_name: Optional[str] = None

def supervisor_node(state: CustomState) -> CustomState:
    # You can log or analyze the state here
    return state

def route_supervisor(state: CustomState) -> str:
    last_msg = state.messages[-1].content.lower()
    if "help" in last_msg:
        return "worker"
    else:
        return "__end__"

from langgraph.graph import StateGraph
from langchain_core.runnables import RunnableLambda

graph = StateGraph(state_schema=CustomState)

graph.add_node("worker", RunnableLambda(worker_agent))
graph.add_node("supervisor", RunnableLambda(supervisor_node))

# Set entry point
graph.set_entry_point("supervisor")

# Conditional edges require a routing function
graph.add_conditional_edges("supervisor", route_supervisor)

# After worker, go back to supervisor
graph.add_edge("worker", "supervisor")

app = graph.compile()

initial_state = CustomState(
    messages=[Message(role="user", content="Hello")],
    user_name="Alice"
)

final_state = app.invoke(initial_state)

# from langgraph.graph import StateGraph
# from langchain_core.runnables import RunnableLambda

# # Example agent node: a worker
# def worker_agent(state: CustomState) -> CustomState:
#     state.messages.append(
#         Message(role="assistant", content=f"Hello {state.user_name}, how can I help you?")
#     )
#     return state

# # Supervisor node
# def supervisor(state: CustomState) -> str:
#     # Decide the next node to call based on state
#     last_msg = state.messages[-1].content.lower()
#     if "help" in last_msg:
#         return "worker"
#     else:
#         return "__end__"

# graph = StateGraph(state_schema=CustomState)

# graph.add_node("worker", RunnableLambda(worker_agent))
# graph.add_node("supervisor", RunnableLambda(supervisor))

# # Supervisor decides next action
# graph.set_entry_point("supervisor")
# graph.add_conditional_edges("supervisor", supervisor)

# # After worker finishes, go back to supervisor
# graph.add_edge("worker", "supervisor")

# # Finalize graph
# app = graph.compile()

# initial_state = CustomState(
#     messages=[Message(role="user", content="Hello")],
#     user_name="Alice"
# )

# final_state = app.invoke(initial_state)

# # View the updated messages
# for msg in final_state.messages:
#     print(f"{msg.role}: {msg.content}")



# from dataclasses import dataclass
# from langgraph.runtime import Runtime
# from langchain_core.messages import AnyMessage
# from langgraph.runtime import get_runtime
# from langgraph.prebuilt.chat_agent_executor import AgentState
# from langgraph.prebuilt import create_react_agent
# from langgraph.prebuilt import create_react_agent
# from langchain_ollama import ChatOllama


# llm = ChatOllama(model = "llama3.2",temperature=0.7)

# @dataclass
# class ContextSchema:
#     user_name: str

# # graph.invoke( 
# #     {"messages": [{"role": "user", "content": "hi!"}]}, 
# #     context={"user_name": "John Smith"} 
# # )


# def get_weather(city: str) -> str:  
#     """Get weather for a given city."""
#     return f"It's always sunny in {city}!"

# def prompt(state: AgentState) -> list[AnyMessage]:
#     runtime = get_runtime(ContextSchema)
#     system_msg = f"You are a helpful assistant. Address the user as {runtime.context.user_name}."
#     return [{"role": "system", "content": system_msg}] + state["messages"]

# agent = create_react_agent(
#     model=llm,
#     tools=[get_weather],
#     prompt=prompt,
#     context_schema=ContextSchema
# )

# response = agent.invoke(
#     {"messages": [{"role": "user", "content": "what is the weather in sf"}]},
#     context={"user_name": "John Smith"}
# )

# print(response)

