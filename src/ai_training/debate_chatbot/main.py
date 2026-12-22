from langgraph.graph import StateGraph, START, END
from langchain_ollama import  OllamaEmbeddings
from dotenv import load_dotenv
from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.runnables import RunnableConfig
from uuid import uuid4
import streamlit as st
from langfuse.langchain import CallbackHandler

from ai_training.debate_chatbot.stream_graph import stream_graph
from ai_training.debate_chatbot.moderator import moderator
from ai_training.debate_chatbot.pro import pro_agent
from ai_training.debate_chatbot.con_agent import con_agent
from ai_training.debate_chatbot.summariser import summariser_agent
from ai_training.debate_chatbot.agent_state import DebateAgentState
from ai_training.debate_chatbot.constants import DB_URI, NAMESPACE
from ai_training.debate_chatbot.graph import graph_builder

load_dotenv()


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

    graph = graph_builder(checkpointer=checkpointer, store=store)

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
            config: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id, 
                    "namespace": NAMESPACE
                    },
                "callbacks": [handler],
                "run_name": "Debate chatbot tracing",
                "metadata": {
                    "langfuse_tags": ["debate"]
                }}
                      
            full_transcript = st.write_stream(stream_graph(query=query, config=config, status=status, graph=graph))

