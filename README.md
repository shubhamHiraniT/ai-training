# AI Training
 
This repository is a practical training workspace for learning how to build AI agents with **LangChain** and **LangGraph** in Python. It contains small, runnable examples that demonstrate agent states, graph workflows, tool calling, memory, routing, web search, SQL querying, prompt templates, and supervisor/sub-agent orchestration.
 
The examples are primarily educational demonstrations. Several scripts execute a sample task when run and print the conversation or result to the terminal.
 
## Repository Purpose
 
The purpose of this repository is to explore and compare common patterns used in modern AI-agent applications, including:
 
- Building nodes and edges into executable LangGraph workflows
- Giving language models access to Python functions and external tools
- Maintaining conversation state across invocations
- Applying short-term and long-term memory patterns to conversational agents
- Routing tasks between nodes or specialized agents
- Connecting an agent to SQL and web-search data sources
- Building retrieval-augmented generation (RAG) pipelines over documents
- Generating structured content through a multi-agent workflow
 
## Assignment: Multi-Agent Blog Generation
 
The assignment implemented in [blog_generator.py](src/ai_training/assignments/blog_generator.py) is to generate a complete, research-backed blog post for a supplied topic through a controlled sequence of specialized AI agents.
 
| Problem-statement requirement | High-level implementation |
|---|---|
| Accept a blog topic | The topic is passed through `AgentState.topic` and used by every agent. |
| Coordinate multiple specialized agents | A supervisor node decides whether to invoke the researcher, analyser, or writer using structured `next_agent` output. |
| Research the topic on the web | The researcher node calls Tavily with up to 20 search results and stores the findings in `state.research_notes`. |
| Analyse and organize the research | The analyser extracts key insights, creates a 4-7 section outline beginning with Introduction and ending with Conclusion, and identifies reference links. |
| Produce structured analysis output | Pydantic models validate the analyser and supervisor responses before routing or writing continues. |
| Write a detailed blog | The writer combines the topic, outline, insights, and references into Markdown content. |
| Use appropriate article length and formatting | The prompt requests approximately 2500-5500 words depending on topic complexity, clear Markdown structure, emphasis, lists, and inline reference links. |
| Avoid unsupported visuals and preserve factual grounding | The prompt prohibits images and generated diagrams and directs the writer to use the research context and reference sources. |
| Save and return the final article | The final blog is written to `<topic>.md` and stored in the `blog` state field. |
 
### Agent Workflow
 
```text
START
  -> Supervisor
       -> Researcher -> Supervisor
       -> Analyser   -> Supervisor
       -> Writer     -> END
```
 
- **Supervisor:** Enforces the overall research -> analysis -> writing sequence and returns the next agent through LangGraph `Command` routing.
- **Researcher:** Uses Tavily web search and writes research results into shared graph state.
- **Analyser:** Uses a prompt template and structured Pydantic output to create the outline, key insights, and reference links.
- **Writer:** Uses the approved research context to generate and save the final Markdown blog.
 
The assignment demonstrates shared state, structured model output, tool use, supervisor-agent delegation, sequential workflow control, and content generation in a LangGraph application.
 
## Assignment: Multi-Agent Debate Chatbot
 
[debate_chatbot.py](src/ai_training/debate_chatbot/debate_chatbot.py) is a Streamlit app in which a moderator runs opening, rebuttal and closing rounds between a Pro agent and a Con agent, then names a winner. A summariser saves the key arguments to PostgreSQL, and later debates on similar topics retrieve them to avoid repeating points.
 
```text
START -> Moderator <-> Pro agent
                   <-> Con agent
                   -> Summariser -> END
```
 
It demonstrates `Command` routing, structured output, streaming responses, a Postgres checkpointer and a Postgres store with vector search. See the [debate chatbot README](src/ai_training/debate_chatbot/README.md) for setup and details.
 
## Topics Covered
 
### LangGraph fundamentals
 
The [LangGraph examples](src/ai_training/langgraph_graphs) cover:
 
- Basic typed state
- Start and end nodes
- Sequential nodes
- Conditional routing and randomly selected branches
- Message-based state
- Tool-node integration
- ReAct-style assistant/tool loops
- Conversation memory with `MemorySaver` and thread IDs
 
### Prompt engineering
 
[prompt_templates.py](src/ai_training/prompt_templates.py) demonstrates LangChain prompt construction, including:
 
- `PromptTemplate`
- Template input variables
- Few-shot examples
- `FewShotPromptTemplate`
- Saving and loading prompt configuration
 
[few_shot_temnplate.json](few_shot_temnplate.json) is an example serialized few-shot prompt for predicting a vehicle's tyre count from a prompt example.
 
### Retrieval-augmented generation (RAG)
 
The [RAG notebooks](src/ai_training/RAG) cover document ingestion, embeddings, vector storage, and retrieval strategies used to ground language-model applications in external content:
 
- Loading PDF pages and web pages into LangChain `Document` objects
- Splitting documents into overlapping chunks and comparing recursive-character and Markdown-header splitting strategies
- Preserving document metadata such as source, page, and chunk position
- Embedding chunks with Ollama embeddings and indexing them in in-memory or persistent vector stores
- Using Chroma and FAISS, including saving and reloading local indexes
- Comparing similarity search, score-returning search, and maximum marginal relevance (MMR)
- Combining vector retrieval with BM25 keyword search or Elasticsearch hybrid search
 
The [PDF loader notebook](src/ai_training/RAG/pdf_loaders.ipynb) and [document splitting exercise](src/ai_training/RAG/excercise_1.ipynb) introduce ingestion, chunking, and metadata. The [embeddings and vectors notebook](src/ai_training/RAG/embeddings_and_vectors.ipynb) demonstrates Chroma, retrievers, MMR, and Elasticsearch. The [vector search exercise](src/ai_training/RAG/exercise_embeddings_and_vectors.ipynb) compares Chroma and FAISS, tests retrieval queries, and explores BM25/vector and Elasticsearch hybrid retrieval.
 
The examples use the included [ISO 27001 PDF](src/ai_training/RAG/iso27001.pdf) to demonstrate indexing and querying. Chroma and FAISS examples save local indexes; Elasticsearch examples require a configured Elasticsearch endpoint and API key.
 
#### Agent memory patterns
 
The [memory patterns notebook](src/ai_training/RAG/memory_patterns.ipynb) and [memory exercise](src/ai_training/RAG/memory_patterns_exercise.ipynb) explore memory for conversational agents:
 
- Short-term conversation memory with LangGraph checkpointers and thread IDs
- Managing long conversations by trimming/removing messages or using summarization middleware
- Long-term user memory stored in a namespaced `InMemoryStore`, including embedding-based search
- Tools for reading and saving user-specific information
- Dynamic system prompts based on runtime context
- Choosing when memory is useful and when a stateless workflow is sufficient
 
#### Website-grounded RAG chatbot
 
The [RAG app exercise](src/ai_training/RAG/rag_app_exercise.ipynb) scrapes selected Talentica web pages with Firecrawl, splits the Markdown content, embeds it with Ollama, and indexes it in a persistent Chroma store. The [chatbot notebook](src/ai_training/RAG/rag_app_exercise_chatbot.ipynb) and [Streamlit app](src/ai_training/RAG/rag_app_exercise_chatbot.py) build on that index to:
 
- Retrieve relevant website passages with maximum marginal relevance (MMR)
- Generate answers grounded in retrieved context rather than general knowledge
- Keep conversation history for follow-up questions
- Return source links with answers; the Python app uses structured output to indicate whether context supports an answer
- Provide a simple Streamlit chat interface in the Python app
 
Run the ingestion notebook first to create the Chroma index used by the chatbot. These exercises require access to Firecrawl, Ollama embeddings, and a configured chat model; the Python app currently uses Google Gemini for answer generation.
 
Example questions and answers:
 
1. **Q: Who are the founders of Talentica?**
   - **A:** Nitin and Manjusha.
   - **Source:** [About Talentica | Team, Recent Awards & Achievements](https://www.talentica.com/about-us/)
2. **Q: How many products has Talentica shipped?**
   - **A:** More than 200 products.
   - **Source:** [Software Product Development Company & Engineering Experts](https://www.talentica.com/)
3. **Q: When was Talentica founded?**
   - **A:** 2003.
   - **Source:** [About Talentica | Team, Recent Awards & Achievements](https://www.talentica.com/about-us/)
4. **Q: What sets Talentica apart?**
   - **A:** Startup velocity with enterprise discipline, the intersection of product engineering and AI, and elite talent amplified by AI.
   - **Sources:** [About Talentica | Team, Recent Awards & Achievements](https://www.talentica.com/about-us/); [Software Product Development Company & Engineering Experts](https://www.talentica.com/)
5. **Q: What is Infosys?**
   - **A:** Sorry, I don't know. This is outside the information indexed for this RAG app.
 
### Tool-using agents
 
The [tool_using_agent examples](src/ai_training/tool_using_agent) demonstrate how agents call and combine tools:
 
- **Calculator agent:** arithmetic tools, tool routing, memory, and conversational state
- **SQL agent:** automatic table discovery, schema inspection, query generation, query validation, and execution against SQLite
- **Web-search agent:** Tavily search, tool-result handling, and summarization
 
The repository includes [Chinook.db](Chinook.db), a SQLite music database used by the SQL-agent example.
 
### Multi-agent and supervisor workflows
 
[blog_generator.py](src/ai_training/assignments/blog_generator.py) implements a supervisor-style blog-generation workflow with specialized agents:
 
1. Supervisor agent selects the next stage
2. Researcher agent searches the web with Tavily
3. Analyser agent creates an outline, key insights, and reference links
4. Writer agent produces the final Markdown blog
 
The workflow also demonstrates Pydantic structured output, LangGraph `Command` routing, prompt templates, and agent handoffs.
 
### Agent versus sub-agent concepts
 
The assignments folder contains written material about:
 
- Agents used as deterministic tools
- Subagents used for parallel or context-heavy work
- Control and context differences
- Cost and debugging trade-offs
- When to use a single agent, agent tools, or subagents
 
See [When to Use an Agent as a Tool vs. an Agent as a Sub-Agent.md](src/ai_training/assignments/When to Use an Agent as a Tool vs. an Agent as a Sub-Agent.md).
 
## Repository Layout
 
```text
src/ai_training/
├── prompt_templates.py       # PromptTemplate and few-shot prompt examples
├── RAG/                      # Document loading, vector search, RAG apps, and agent memory exercises
├── langgraph_graphs/         # Basic graphs, routing, tools, and memory
├── tool_using_agent/         # Calculator, SQL, and web-search agents
├── assignments/              # Blog generator and agent architecture notes
└── debate_chatbot/           # Multi-agent debate app with persistent memory
Chinook.db                    # SQLite database for SQL-agent examples
few_shot_temnplate.json       # Saved few-shot prompt template
pyproject.toml                # Python project metadata
uv.lock                       # Locked development dependencies
```
 
## Requirements
 
- Python 3.13 or later
- [uv](https://docs.astral.sh/uv/) for environment and dependency management
- API credentials for the providers used by each example
 
Depending on the example, configure:
 
```dotenv
GOOGLE_API_KEY=...
OPENROUTER_API_KEY=...
TAVILY_API_KEY=...
```
 
The debate chatbot also needs PostgreSQL with pgvector and the Ollama `qwen3-embedding` model.
 
The blog generator can use a local Ollama model instead of a hosted model:
 
```text
ollama run qwen2.5:14b
```
 
Create a `.env` file in the repository root. The environment is loaded with `python-dotenv` throughout the examples.
 
## Setup
 
 
```bash
uv sync
```
 
Activate the virtual environment if needed:
 
```bash
source .venv/bin/activate
```
 
## Running Examples
 
Run an example as a module from the repository root:
 
```bash
python src/ai_training/langgraph_graphs/simple_graph.py
python src/ai_training/langgraph_graphs/memory_agent.py
python src/ai_training/tool_using_agent/calculator.py
python src/ai_training/tool_using_agent/web_search_agent.py
python src/ai_training/tool_using_agent/sql_agent.py
```
 
You can also run files through `uv`:
 
```bash
uv run python src/ai_training/langgraph_graphs/base_agent.py
```
 
The debate chatbot is a Streamlit app, so start it with:
 
```bash
uv run streamlit run src/ai_training/debate_chatbot/debate_chatbot.py
```
 
Most scripts contain a hard-coded demonstration prompt and do not provide an interactive prompt. Update or uncomment the relevant sample section in a file to try a different input.
 
## Main Libraries and Integrations
 
- LangChain Core
- LangGraph
- LangChain Google Generative AI
- LangChain OpenRouter
- LangChain Ollama
- LangChain Tavily
- Pydantic
- Python dotenv
- Streamlit
- PostgreSQL (LangGraph checkpointer and store)
- SQLite
 