from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage

from dotenv import load_dotenv

load_dotenv()


def multiply(a: int, b: int)->int:
    """
    Multiplies a and b

    Args:
        a: First int
        b: Second int
    """
    return a*b

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools([multiply])

def tool_calling_node(state:MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("tool_calling_node", tool_calling_node)
builder.add_node("tools", ToolNode([multiply]))

builder.add_edge(START, "tool_calling_node")
builder.add_conditional_edges("tool_calling_node", tools_condition)
builder.add_edge("tools", END)

graph= builder.compile()

messages = graph.invoke({"messages": [HumanMessage(content="what is 5 multiplied with 4")]})
for m in messages["messages"]:
    m.pretty_print()