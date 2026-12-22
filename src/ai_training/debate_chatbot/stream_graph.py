from langfuse import propagate_attributes
from langchain_core.runnables import RunnableConfig
from typing import Any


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


def stream_graph(query: str, config: RunnableConfig, status: Any, graph:Any):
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

