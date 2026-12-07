from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_openrouter import ChatOpenRouter
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

def search_on_web(user_uery):
    """
    Searches on the web using tavily provider.
    
    args: 
        user_query: user asked query
    """
    search_tool = TavilySearch(max_results=5)
    print("execute search")
    results = search_tool.invoke({"query": user_uery})
    return {"messages": [results]}

model_with_tools = model.bind_tools([search_on_web])

def assistant(state:MessagesState):
    print("in assistant")
    return {"messages": model_with_tools.invoke(state["messages"])}

def summariser(state: MessagesState):
    print("in summariser")
    system_prompt = "You are a professional summariser. Your task is to summarise the given messages in under 200 words"
    return {"messages": model.invoke([SystemMessage(content=system_prompt)] + state["messages"])}

def should_summarise(state:MessagesState):
    last_msg = state["messages"][-1]
    print(isinstance(last_msg, ToolMessage))
    if isinstance(last_msg, ToolMessage):
        return "summariser"
    return END


builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode([search_on_web]))
builder.add_node("summariser", summariser)

builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_conditional_edges("tools", should_summarise)
builder.add_edge("summariser", END)

graph = builder.compile()

messages = graph.invoke({"messages": [HumanMessage(content="What are the new updates with NVIDIA CEO's case?")]})
for m in messages["messages"]:
    m.pretty_print()