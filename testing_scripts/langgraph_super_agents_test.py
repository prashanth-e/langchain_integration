from langgraph.graph import START,StateGraph,END
from langgraph.graph.message import add_messages

from typing import List,Dict,Annotated,TypedDict,Optional,Literal
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

from langchain_ollama import ChatOllama

from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor


llm = ChatOllama(model = "llama3.2",temperature=0.7)

# Enter your query: Write a Python function to reverse a string.
# Enter your query: What is the sum of 10 and 5?


def book_hotel(hotel_name: str):
    """Book a hotel"""
    return f"Successfully booked a stay at {hotel_name}."

def book_flight(from_airport: str, to_airport: str):
    """Book a flight"""
    return f"Successfully booked a flight from {from_airport} to {to_airport}."

flight_assistant = create_react_agent(
    model=llm,
    tools=[book_flight],
    prompt="You are a flight booking assistant",
    name="flight_assistant"
)

hotel_assistant = create_react_agent(
    model=llm,
    tools=[book_hotel],
    prompt="You are a hotel booking assistant",
    name="hotel_assistant"
)

supervisor = create_supervisor(
    agents=[flight_assistant, hotel_assistant],
    model=llm,
    prompt=(
        "You manage a hotel booking assistant and a"
        "flight booking assistant. Assign work to them."
    )
).compile()

for chunk in supervisor.stream(
    {
        "messages": [
            {
                "role": "user",
                "content": "book a flight from BOS (Boston) to JFK (New York) and a stay at McKittrick Hotel"
            }
        ]
    }
):
    print("chunk data:", chunk)
    
    for agent_name, agent_data in chunk.items():
        messages = agent_data.get("messages", [])
        for msg in messages:
            print(f"{agent_name}: {msg.content}")
    
    # for event in chunk:
    #     print(event,type(event))        
    #     # event['messages'][-1].pretty_print()
    

