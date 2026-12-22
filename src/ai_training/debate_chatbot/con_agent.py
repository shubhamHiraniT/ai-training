from typing import Literal
from langgraph.types import Command

from ai_training.debate_chatbot.llm import streaming_llm
from ai_training.debate_chatbot.agent_state import DebateAgentState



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

        Word limits: {word_limit}.
        
        History: {transcript}
        Also you don't need to repeat the previous topics on which you have already argued. 
        The points on which you have already argued are as below.
        Points: {cons_points}
        """
    
    con_agent_prompt = con_agent_template.format(topic=state["topic"], 
                                                 current_round=state["current_round"],
                                                 word_limit=state["word_limit"],
                                                 transcript=state["transcript"],
                                                 cons_points=state['retrieved_memory'].get("cons arguments"))

    response = streaming_llm.invoke([con_agent_prompt])
    response_text = response.content[0]["text"]
    return Command(goto="moderator", update={"transcript": f"Con agent {state["current_round"]} round - {response_text}"})
