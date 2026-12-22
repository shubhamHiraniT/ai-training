from typing import Literal
from langgraph.runtime import Runtime
from langchain_core.runnables import RunnableConfig
from uuid import uuid4

from ai_training.debate_chatbot.llm import llm
from ai_training.debate_chatbot.agent_state import DebateAgentState, SummariserAgentBaseSchema


def summariser_agent(state: DebateAgentState, config: RunnableConfig, runtime:Runtime) -> Literal["__end__"]:
    summariser_agent_prompt = """
    You are a summarise agent whose work is to summarise the entire transcript that has been provided to you.

    transcript: {transcript}

    You need to give the key points of arguments of pro agent and con agent.
    """
    prompt = summariser_agent_prompt.format(transcript=state["transcript"])
    response = llm.with_structured_output(SummariserAgentBaseSchema).invoke([prompt])

    print(state['transcript'])

    content = f"topic: {state["topic"]} \npro argument: {response.pro.arguments} \ncon arguments: {response.cons.arguments} \nWinner: {state['winner']}\n Winning reason: {state["winner_reason"]}"
    store = runtime.store
    data = {"topic": state['topic'],
            "winner": state['winner'],
            'winning_reason': state['winner_reason'],
            "pro arguments": response.pro.arguments,
            "con arguments": response.cons.arguments}

    store.put(namespace=config["configurable"]["namespace"],key=str(uuid4()),value=data)

