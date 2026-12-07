from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

load_dotenv()

def multiply(a:int, b:int) -> int:
    """
    Multiplies a and b

    args:
        a: first int
        b: second int
    """
    return a*b

def addition(a:int, b:int) -> int:
    """
    Adds a and b

    args:
        a: first int
        b: second int
    """

    return a +b

def divide(a:int, b:int) -> float:
    """
    Divides a and b

    args:
        a: first int
        b: second int
    """
    return a/b

tools = [multiply, addition, divide]

memory = MemorySaver()


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools(tools)

sys_msg = SystemMessage(content="You are a helpful assistant tasked with performing arithmetic on a set of inputs.")

def assistant(state: MessagesState):
    messages = llm_with_tools.invoke([sys_msg] + state["messages"])
    return {"messages": [messages]}

graph = StateGraph(MessagesState)

graph.add_node("assistant", assistant)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "assistant")
graph.add_conditional_edges("assistant", tools_condition)
graph.add_edge("tools", "assistant")
react_graph = graph.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "1"}}

messages = [HumanMessage(content="Add 3 and 4.")]
react_graph.invoke({"messages": messages}, config=config)

messages = [HumanMessage(content="Multiply the output by 2.")]
messages = react_graph.invoke({"messages": messages}, config=config)
for m in messages['messages']:
    m.pretty_print()
