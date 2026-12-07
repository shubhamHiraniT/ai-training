from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()


def multiply(a: int, b: int) -> int:
    """
    Multiplies a and b

    Args:
        a: first int
        b: second int
    """
    return a * b

def add(a: int, b: int) -> int:
    """
    Adds a and b
    
        Args:
            a: first int
            b: second int
    """
    return a + b

def divide(a: int, b: int) -> float:
    """
    Divides a and b
    
        Args:
            a: first int
            b: second int
    """
    return a / b

def substract(a: int, b: int) -> int:
    """
    Substracts a and b
    
        Args:
            a: first int
            b: second int
    """
    return a - b

def power(a: int, b: int) -> int:
    """
    Returns A to the power of b
    
        Args:
            a: first int
            b: second int
    """
    return a ^ b

def modulus(a: int, b: int) -> int:
    """
    Returns Modulus of a to b
    
        Args:
            a: first int
            b: second int
    """
    return a % b


llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
llm_with_tools = llm.bind_tools([multiply, add, substract, divide, power, modulus])

system_message = SystemMessage(content="You are a calculator agent. You need to perform the arithmetic operations that is been asked by the user")

def assistant(state:MessagesState):
    messages = [system_message]+ state["messages"]
    return {"messages": llm_with_tools.invoke(messages)}

memory = MemorySaver()
builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant)

builder.add_node("tools", ToolNode([multiply, add, substract, divide, power, modulus]))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")
graph = builder.compile(checkpointer=memory)

print("Started")

config = {"configurable": {"thread_id": "1"}}

messages = graph.invoke({"messages": [HumanMessage(content="Add 4 and 6")]}, config=config)
print("1")
graph.invoke({"messages": [HumanMessage(content="multiply that by 4")]}, config=config)
print("1")
graph.invoke({"messages": [HumanMessage(content="Now substract 2 from it")]},config=config)
print("1")
graph.invoke({"messages": [HumanMessage(content="now give me modulas of that by 8")]}, config=config)
print("1")
# graph.invoke({"messages": [HumanMessage(content="what is the power of that by 3")]}, config=config)
# print("1")
graph.invoke({"messages": [HumanMessage(content="now divide it by 5")]}, config=config)
print("1")
message = graph.invoke({"messages": [HumanMessage(content="now multiply it by 10")]}, config=config)
print("1")
for m in message['messages']:
    m.pretty_print()