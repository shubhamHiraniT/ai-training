from langgraph.graph import StateGraph, START, END
from ai_training.debate_chatbot.moderator import moderator
from ai_training.debate_chatbot.pro import pro_agent
from ai_training.debate_chatbot.con_agent import con_agent
from ai_training.debate_chatbot.summariser import summariser_agent
from ai_training.debate_chatbot.agent_state import DebateAgentState

def graph_builder(checkpointer, store):
    
    builder = StateGraph(DebateAgentState)

    builder.add_node("moderator", moderator)
    builder.add_node("pro agent", pro_agent)
    builder.add_node("con agent", con_agent)
    builder.add_node("summariser agent", summariser_agent)

    builder.add_edge(START, "moderator")
    builder.add_edge("pro agent", "moderator")
    builder.add_edge("con agent", "moderator")
    builder.add_edge("summariser agent", END)

    graph = builder.compile(checkpointer=checkpointer, store=store)
    return graph