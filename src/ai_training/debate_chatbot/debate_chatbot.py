from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from typing import Literal, Any, TypedDict, Annotated
import operator
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langgraph.store.postgres import PostgresStore
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.runtime import Runtime
from langchain_core.runnables import RunnableConfig
from psycopg.rows import dict_row
from uuid import uuid4
import streamlit as st
from langfuse import propagate_attributes
from langfuse.langchain import CallbackHandler

load_dotenv()

DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres"

NAMESPACE = ("debate chatbot",)


# llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", disable_streaming=True)
# streaming_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", streaming=True)
# llm = ChatOllama(model="qwen3:4b", disable_streaming=True)
# streaming_llm = ChatOllama(model="qwen3:4b", streaming=True)
llm= ChatOpenAI(model="gpt-6-luna", disable_streaming=True)
streaming_llm= ChatOpenAI(model="gpt-6-luna", streaming=True)

class ModeratorNextAgentSchema(BaseModel):
    next_agent: Literal["pro agent", "con agent", "summariser agent"]
    word_limit: Literal["500","200", "100"] | None
    current_debate_round: Literal["opening", "rebuttal", "closing"] | None = Field(default=None, description="Current debate round among the given value")
    winner: Literal["pro agent", "con agent"] | None = Field(default=None,description="winner of the entire debate. Only provide winner after the three rounds completed otherwise return None")
    winner_reasoning: str | None = Field(default=None, description="50 words Reason on why you have selected particular agent as the winner of the entire debate. Only provide winner reason after the three rounds completed otherwise return None")

class DebateAgentState(TypedDict):
    topic: str
    current_round: Literal["opening", "rebuttal", "closing"] | None = None
    transcript: Annotated[str, operator.add]
    word_limit: int
    retrieved_memory: dict[Any]
    winner: Literal["pro agent", "con agent"] | None  = None
    winner_reason: str | None = None
    


class SubagentArgumentsStructure(BaseModel):
    arguments: str = Field(description="Based on the given role/subagent you need to provide arguments")


def moderator(state: DebateAgentState, runtime:Runtime) -> Command[Literal["pro agent", "con agent", "summariser agent"]]:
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
        hidden_context =  store.search(NAMESPACE, query=state['topic'], limit=5)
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
    transcript_statement = f"Supervisor passes the flow to the {response.next_agent}"
    
    return Command(goto=response.next_agent, update={"current_round": response.current_debate_round, "word_limit": response.word_limit, "transcript": transcript_statement, 'retrieved_memory': retrived_memory})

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

    Word limits: {word_limit}.

    History: {transcript}

    Also you don't need to repeat the previous topics on which you have already argued. 
    The points on which you have already argued are as below.
    Points: {pro_points}
    """

    pro_agent_prompt = pro_agent_template.format(topic=state["topic"], 
                                                 current_round=state["current_round"],
                                                 word_limit=state["word_limit"],
                                                 transcript=state["transcript"],
                                                 pro_points=state['retrieved_memory'].get("pro arguments"))

    response = streaming_llm.invoke([pro_agent_prompt])
    response_text = response.content
    return Command(goto="moderator", update={"transcript": f"Pro agent - {response_text}"})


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
    response_text = response.content
    return Command(goto="moderator", update={"transcript": f"Con agent - {response_text}"})

class KeyArgumentSchema(BaseModel):
    arguments: list[str]


class SummariserAgentBaseSchema(BaseModel):
    pro: KeyArgumentSchema
    cons: KeyArgumentSchema

def summariser_agent(state: DebateAgentState, runtime:Runtime) -> Literal["__end__"]:
    summariser_agent_prompt = """
    You are a summarise agent whose work is to summarise the entire transcript that has been provided to you.

    transcript: {transcript}

    You need to give the key points of arguments of pro agent and con agent.
    """
    prompt = summariser_agent_prompt.format(transcript=state["transcript"])
    response = llm.with_structured_output(SummariserAgentBaseSchema).invoke([prompt])

    content = f"topic: {state["topic"]} \npro argument: {response.pro.arguments} \ncon arguments: {response.cons.arguments} \nWinner: {state['winner']}\n Winning reason: {state["winner_reason"]}"
    store = runtime.store
    data = {"topic": state['topic'],
            "winner": state['winner'],
            'winning_reason': state['winner_reason'],
            "pro arguments": response.pro.arguments,
            "con arguments": response.cons.arguments}

    store.put(namespace=NAMESPACE,key=str(uuid4()),value=data)


def extract_chunk_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return ""


def stream_graph(query: str, config: RunnableConfig, status: Any):
    current_speaker = None
    with propagate_attributes(trace_name=  query, 
                              session_id= config["configurable"].get("thread_id"),
                              tags=["debate chatbot"]):

        for chunk in graph.stream(
            {"topic": query},
            stream_mode=["updates", "messages", "checkpoints"],
            version="v2",
            subgraphs=True,
            config=config,
        ):
            if chunk["type"] == "updates":
                for node_name, state in chunk["data"].items():
                    if state:
                        current_round = state.get("current_round")
                        if current_round == "opening":
                            status.update(label="Opening round", state="running", expanded=True)
                        elif current_round == "rebuttal":
                            status.update(label="Rebutting round", state="running", expanded=True)
                        elif current_round == "closing":
                            status.update(label="Closing round", state="running", expanded=True)

                        if state.get("winner"):
                            status.update(label="Summarising debate...", state="running")
                            yield f"\n\n---\n**Winner:** {state['winner']} — {state.get('winner_reason', '')}"

                    if node_name == "summariser agent":
                        status.update(label="Debate completed", state="complete", expanded=False)

            elif chunk["type"] == "messages":
                message_chunk, metadata = chunk["data"]
                speaker = metadata.get("langgraph_node")
                if speaker not in ["summariser agent", "moderator"]:
                    text = extract_chunk_text(message_chunk.content)
                    if not text:
                        continue

                    if speaker != current_speaker:
                        prefix = "\n\n" if current_speaker else ""
                        current_speaker = speaker
                        yield f"{prefix}### {speaker.title()}\n\n"

                    yield text


with (
    PostgresStore.from_conn_string(DB_URI,  index={
            "embed": OllamaEmbeddings(model='qwen3-embedding', dimensions=1024),
            "fields": ["topic"],
            "dims": 1024
        },) as store,
    PostgresSaver.from_conn_string(DB_URI) as checkpointer,
):
    store.setup()
    checkpointer.setup()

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

    st.title("Debate Chatbot")
    query = st.text_input(
        label="Please provide topic for debate",
        placeholder="Enter your topic here...",
        help="Press Enter to submit your topic."
        )

    if st.button("Submit", type="primary"):
        handler = CallbackHandler()
        thread_id = str(uuid4())
        if query.strip():
            status = st.status("Agents are debating...", expanded=True)
            config = {"configurable": {"thread_id": thread_id},
                      "callbacks": [handler],
                      "run_name": "Debate chatbot tracing",
                      "metadata": {
                          "langfuse_tags": ["debate"]
                      }}
            full_transcript = st.write_stream(stream_graph(query=query, config=config, status=status))