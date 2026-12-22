from typing import Literal
from langgraph.runtime import Runtime
from langgraph.types import Command
from langchain_core.runnables import RunnableConfig
from uuid import uuid4

from ai_training.debate_chatbot.llm import llm
from ai_training.debate_chatbot.agent_state import DebateAgentState, ModeratorNextAgentSchema


def moderator(state: DebateAgentState, config:RunnableConfig, runtime:Runtime) -> Command[Literal["pro agent", "con agent", "summariser agent"]]:
    moderator_system_prompt = """
    You are a supervisor agent, which is assigned to a task to moderator the entire debate chatbot flow.
    your task is to control the debate task and timings.
    You will be given a topic of the debate.
    Topic: {topic}
    You have these 2 sub agents that you need to manage.
    1 - Pro agent
    2 - con agent

    you need to manage to whcih agent to give turn to.
    After Pro agents turn you have to give turn to con agent.
    You need to ensure the structured rounds.
    At the end you need to summarise the argument keeping yourself as neutral and giving weights to above 2 sub agents arguments only and then based on these arguments you need to declare the winner.

    Structure of the debate:
    1 - Opening round, from moderator it goes to pro agent where it needs to generate 200 words argument and then assign the flow to con agent.
    2 - Rebuttal round. pro agent - 100 words arguments that also counter Con agents previous argument. Con agent - 100 words arguments that also counter Pro agents prevous arguments.
    3 - Closing remarks. Pro agent - 50-100 words closing summary and some arguments. Con agent - 50-100 words closing summary with some arguments.

    After these 3 rounds you need to Summarises both sides arguments in under 500 words and then you also needs to give winner along with justification as well.
    
    Here is transcript history: {transcript}
    """

    if state.get("current_round", None) is None:
        # fetch previous memory using topic
        store = runtime.store
        hidden_context =  store.search(config["configurable"]['namespace'], query=state['topic'], limit=5)
        matched_context = [
            item.value
            for item in hidden_context
            if item.score is not None and item.score >= 0.75
        ]
        print("fetched data from memory", hidden_context)
        pro_arguments = []
        cons_arguments = []
        for info in matched_context:
            pro_arguments.extend(info['pro arguments'])
            cons_arguments.extend(info['con arguments'])
        retrived_memory = {"pro arguments": pro_arguments,
                           "cons arguments": cons_arguments}
    else:
        retrived_memory = state['retrieved_memory']
        


    prompt = moderator_system_prompt.format(topic=state["topic"],
                                            transcript=state.get('transcript', ""))

    response = llm.with_structured_output(ModeratorNextAgentSchema).invoke([prompt])

    if response.winner:
        return Command(goto="summariser agent", update={"winner": response.winner, "winner_reason": response.winner_reasoning})

    # print(f"{response.next_agent} is {response.current_debate_round}")
    transcript_statement = f"Supervisor passes the flow to the {response.next_agent} \n"
    
    return Command(goto=response.next_agent, update={"current_round": response.current_debate_round, "word_limit": response.word_limit, "transcript": transcript_statement, 'retrieved_memory': retrived_memory})
