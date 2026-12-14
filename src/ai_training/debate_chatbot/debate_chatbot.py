from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import Command
from typing import Literal
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class ModeratorNextAgentSchema(BaseModel):
    next_agent: Literal["pro agent", "con agent"]
    reasoning: str = Field(description="Reasoning on why to select next agent in 1-2 lines.")
    current_debate_round: Literal["opening", "rebuttal", "closing"] | None = Field(default=None, description="Current debate round among the given value")
    winner: Literal["pro agent", "con agent"] | None = Field(default=None,description="winner of the entire debate. Only provide winner after the three rounds completed otherwise return None")
    winner_reasoning: str | None = Field(default=None, description="50 words Reason on why you have selected particular agent as the winner of the entire debate. Only provide winner reason after the three rounds completed otherwise return None")

class DebateAgentState(MessagesState):
    topic: str
    current_round: Literal["opening", "rebuttal", "closing"] | None = None


class SubagentArgumentsStructure(BaseModel):
    arguments: str = Field(description="Based on the given role/subagent you need to provide arguments")


def moderator(state: DebateAgentState) -> Command[Literal["pro agent", "con agent", "__end__"]]:
    moderator_system_prompt = """
    You are a supervisor agent, which is assigned to a task to moderator the entire debate chatbot flow.
    your task is to control the debate task and timings.
    You will be given a topic of the debate.
    Topic: {topic}
    You have these 2 sub agents that you need to manage.
    1 - Pro agent
    2 - con agent

    you need to manage to whcih agent to give turn to.
    You need to ensure the structured rounds.
    At the end you need to summarise the argument keeping yourself as neutral and giving weights to above 2 sub agents arguments only and then based on these arguments you need to declare the winner.

    Structure of the debate:
    1 - Opening round, from moderator it goes to pro agent where it needs to generate 200 words argument and then assign the flow to con agent.
    2 - Rebuttal round. pro agent - 100 words arguments that also counter Con agents previous argument. Con agent - 100 words arguments that also counter Pro agents prevous arguments.
    3 - Closing remarks. Pro agent - 50-100 words closing summary and some arguments. Con agent - 50-100 words closing summary with some arguments.

    After these 3 rounds you need to Summarises both sides arguments in under 500 words and then you also needs to give winner along with justification as well.
    """

    prompt = moderator_system_prompt.format(topic=state["topic"])

    response = llm.with_structured_output(ModeratorNextAgentSchema).invoke([prompt] + state["messages"])

    if response.winner:
        return Command(goto="__end__", update={"winner": response.winner, "winnig_reason": response.winning_reason})
    return Command(goto=response.next_agent, update={"messages": [AIMessage(content=response.reasoning)], "current_round": response.current_debate_round})

def pro_agent(state: DebateAgentState) -> Command[Literal["moderator"]]:
    pro_agent_template = """
    You are a sub agent that is a part of a debate. Your task is to provide arguments in debate on a positive side of a given topic.
    You are assigned with a topic. Topic: {topic}.
    There will be 3 rounds inside a debate. Based on the different rounds you need to give different answers.
    
    Current round of debate: {current_round}

    Answer structure based on the debate round:
    Opening round
        - You need to give arguments in favour of topic in 200 words
    Rebuttal round
        - You need to give arguments in favour of the topic in 100 words and you must counter the con agent's argument as well.
    Closing round
        - You need give closing remarks on the given topic in 50-100 words. 
    """

    pro_agent_prompt = pro_agent_template.format(topic=state["topic"], current_round=state["current_round"])

    response = llm.with_structured_output(SubagentArgumentsStructure).invoke([pro_agent_prompt] + state["messages"])

    return Command(goto="moderator", update={"messages": HumanMessage(content=response.arguments)})

def con_agent(state: DebateAgentState) -> Command[Literal["moderator"]]:
    con_agent_template = """
        You are a sub agent that is a part of a debate. Your task is to provide arguments in debate on a negative side of a given topic.
        You are assigned with a topic. Topic: {topic}.
        There will be 3 rounds inside a debate. Based on the different rounds you need to give different answers.
        
        Current round of debate: {current_round}
    
        Answer structure based on the debate round:
        Opening round
            - You need to give arguments against the topic in 200 words
        Rebuttal round
            - You need to give arguments against the topic in 100 words and you must counter the pro agent's argument as well.
        Closing round
            - You need give closing remarks on the given topic in 50-100 words. 
        """
    
    con_agent_prompt = con_agent_template.format(topic=state["topic"], current_round=state["current_round"])

    response = llm.with_structured_output(SubagentArgumentsStructure).invoke([con_agent_prompt] + state["messages"])

    return Command(goto="moderator", update={"messages": HumanMessage(content=response.arguments)})

checkpointer = InMemorySaver()
builder = StateGraph(DebateAgentState)

builder.add_node("moderator", moderator)
builder.add_node("pro agent", pro_agent)
builder.add_node("con agent", con_agent)

builder.add_edge(START, "moderator")
builder.add_edge("pro agent", "moderator")
builder.add_edge("con agent", "moderator")

graph = builder.compile()

