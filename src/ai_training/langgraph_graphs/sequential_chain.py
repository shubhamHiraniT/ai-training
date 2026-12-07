from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from dotenv import load_dotenv

load_dotenv()
messages = [AIMessage(content=f"So you said you were researching ocean mammals?", name="Model")]
messages.append(HumanMessage(content=f"Yes, that's right.",name="Lance"))
messages.append(AIMessage(content=f"Great, what would you like to learn about.", name="Model"))
messages.append(HumanMessage(content=f"I want to learn about the best place to see Orcas in the US.", name="Lance"))

for m in messages:
    m.pretty_print()


from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_output_tokens=200)
# result = llm.invoke(messages)
# print(result)


def multiply(a: int, b: int)->int:
    """
    Multiplies a and b

    Args:
        a: First int
        b: Second int
    """
    return a*b


llm_with_tools = llm.bind_tools([multiply])
# tool_call = llm_with_tools.invoke([HumanMessage(content="What is 4 multiplied by 5")])
# print(tool_call)

from langgraph.graph import MessagesState
from IPython.display import Image, display
from langgraph.graph import StateGraph, START, END

def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_edge(START, "tool_calling_llm")
builder.add_edge("tool_calling_llm", END)

graph = builder.compile()

graph.invoke({"messages": HumanMessage(content="Hello!")})
messages = graph.invoke({"messages": HumanMessage(content="Multiply 2 and 3")})
print(messages)
# for m in messages:
#     m.pretty_print()


