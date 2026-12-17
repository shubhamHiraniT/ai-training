# Multi-Agent Debate Chatbot
 
A Streamlit app in which LLM agents debate a topic you type in. A moderator runs three rounds between a Pro agent and a Con agent, picks a winner, and a summariser saves each side's key arguments so later debates on similar topics can avoid repeating them.
 
Built with LangGraph, Gemini, PostgreSQL and Ollama embeddings. All the code is in [debate_chatbot.py](debate_chatbot.py).
 
## Graph
 
![LangGraph diagram of the moderator, pro, con and summariser nodes](Screenshot%202026-12-17%20124305.png)
 
| Node | Role |
|---|---|
| `moderator` | Chooses the next speaker, round and word limit using structured output. After the three rounds it names the winner and gives a reason. |
| `pro agent` | Argues for the topic, then returns control to the moderator. |
| `con agent` | Argues against the topic, then returns control to the moderator. |
| `summariser agent` | Extracts both sides' key arguments and stores them with the topic, winner and reason. |
 
Routing uses LangGraph `Command` objects, so the moderator and the debaters decide the next node at run time.
 
## Debate format
 
| Round | Pro and Con each give |
|---|---|
| Opening | About 200 words |
| Rebuttal | About 100 words, including a counter to the other side |
| Closing | 50 to 100 words |
 
Pro speaks first in the opening round. The round order and word limits are set in the prompts, so the model follows them but the code does not enforce them.
 
## State and memory
 
The graph state holds the topic, current round, transcript, word limit, retrieved memory, winner and winning reason. New transcript entries are appended to the existing text.
 
- **Checkpointer (`PostgresSaver`)** saves graph state while a debate runs. Each submission gets a new thread ID, so one debate does not continue from another.
- **Store (`PostgresStore`)** keeps results across debates. Topics are embedded with `qwen3-embedding` (1024 dimensions).
 
When a debate starts, the moderator searches the store for up to 5 similar topics and keeps those with a similarity score of at least 0.75. Their arguments are passed to the matching agent as points it should not repeat.
 
## Prerequisites
 
- Python 3.13 or later and [uv](https://docs.astral.sh/uv/)
- A Google API key for Gemini
- PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension
- [Ollama](https://ollama.com/) running locally
 
## Setup
 
Run these from the repository root.
 
1. Install dependencies:
 
   ```bash
   uv sync
   ```
 
2. Add your key to a `.env` file in the repository root:
 
   ```dotenv
   GOOGLE_API_KEY=your-key
   ```
 
3. Start PostgreSQL with pgvector. With Docker:
 
   ```bash
   docker run -d --name debate-postgres \
     -e POSTGRES_PASSWORD=postgres \
     -p 5432:5432 \
     pgvector/pgvector:pg17
   ```
 
   The app connects to `postgresql://postgres:postgres@localhost:5432/postgres`. To use another database, change `DB_URI` in `debate_chatbot.py`. These credentials are for local use only.
 
4. Download the embedding model:
 
   ```bash
   ollama pull qwen3-embedding
   ```
 
The app creates its tables on startup.
 
## Run
 
```bash
uv run streamlit run src/ai_training/debate_chatbot/debate_chatbot.py
```
 
Enter a topic, for example `Remote work is better than office work`, and click **Submit**. The arguments stream in as each agent writes them, followed by the winner and the reason. The summariser's output is saved to the store and not shown on screen.
 
## Using other models
 
The script has commented-out lines for Ollama (`qwen3:4b`) and OpenAI. To switch, replace both `llm` and `streaming_llm`. OpenAI also needs `OPENAI_API_KEY` in `.env`. The chosen model must support structured output.
 