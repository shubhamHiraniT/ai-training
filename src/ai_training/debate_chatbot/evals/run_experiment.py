# evals/run_experiment.py
from uuid import uuid4
from dotenv import load_dotenv
from langfuse import get_client, Evaluation
from langfuse.langchain import CallbackHandler
from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_ollama import OllamaEmbeddings

from ai_training.debate_chatbot.graph import graph_builder                     
from helpers import parse_turns, score_word_limits
from ai_training.debate_chatbot.constants import DB_URI

load_dotenv()
langfuse = get_client()

TOPICS = ["Remote work is better than office work"]
DATA = [{"input": t, "expected_output": None} for t in TOPICS]

def run(graph):
    def debate_task(*, item, **kwargs):
        topic = item["input"]
        thread_id = str(uuid4())
        config = {
            "configurable": {
                "thread_id": thread_id,
                "namespace": ("eval", "word-limit-v1", thread_id), 
            },
            "callbacks": [CallbackHandler()],
            "run_name": "Debate eval",
            "metadata": {"langfuse_tags": ["eval"], "langfuse_session_id": thread_id},
        }
        final = graph.invoke({"topic": topic}, config=config)
        return final["transcript"]      

    def word_limit_evaluator(*, input, output, **kwargs):
        value, comment = score_word_limits(parse_turns(output))
        return Evaluation(name="word_limit_compliance", value=value, comment=comment)

    result = langfuse.run_experiment(
        name="Debate word limits",
        data=DATA,
        task=debate_task,
        evaluators=[word_limit_evaluator],
        max_concurrency=1,
    )
    print(result.format())

if __name__ == "__main__":
    with (
        PostgresStore.from_conn_string(DB_URI, index={
            "embed": OllamaEmbeddings(model='qwen3-embedding', dimensions=1024),
            "fields": ["topic"],
            "dims": 1024
        },) as store,
        PostgresSaver.from_conn_string(DB_URI) as checkpointer,
    ):
        store.setup(); checkpointer.setup()
        run(graph_builder(store=store, checkpointer=checkpointer))
    langfuse.shutdown()