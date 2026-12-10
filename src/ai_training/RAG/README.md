# Talentica Website RAG Chatbot

This app answers questions about Talentica using content retrieved from selected Talentica website pages. It demonstrates a retrieval-augmented generation (RAG) workflow: website content is collected and indexed, relevant passages are retrieved for each question, and a language model answers using that context. If the indexed pages do not contain the answer, the app is instructed to say that it does not know.

## How It Works

1. [rag_app_exercise.ipynb](rag_app_exercise.ipynb) scrapes selected Talentica pages with Firecrawl, splits the Markdown content, creates embeddings with Ollama, and stores the documents in a persistent Chroma vector store.
2. [rag_app_exercise_chatbot.py](rag_app_exercise_chatbot.py) retrieves relevant chunks from that store using maximum marginal relevance (MMR).
3. The app combines the retrieved context with the user question and sends it to Google Gemini for a concise, context-grounded answer.
4. Conversation history is passed along for follow-up questions. Source page links are included when the retrieved context supports an answer.
5. Streamlit provides the question input and displays the response.

## Requirements

- Python 3.13 or later and the repository's Python environment
- The project dependencies used by the app: Streamlit, LangChain integrations for Chroma and Ollama, Google Generative AI, and `python-dotenv`
- Firecrawl access for the ingestion notebook
- Ollama installed and running locally
- Google Gemini API access for answer generation

Create a `.env` file in the repository root with the credentials used by the integrations:

```dotenv
FIRECRAWL_API_KEY=your-firecrawl-api-key
GOOGLE_API_KEY=your-google-api-key
```

Pull the embedding model used by both indexing and retrieval:

```bash
ollama pull qwen3-embedding
```

## Build the Index and Run the App

Run the cells in [rag_app_exercise.ipynb](rag_app_exercise.ipynb) to scrape the website and create the Chroma index. The ingestion notebook and chatbot use the relative index path `./rag_exercise1`; run both with the repository root as the working directory so they use the same index.

Then, from the repository root, start the chatbot:

```bash
streamlit run src/ai_training/RAG/rag_app_exercise_chatbot.py
```

The app currently uses the `gemini-3.5-flash-lite` model for generation. The chatbot notebook, [rag_app_exercise_chatbot.ipynb](rag_app_exercise_chatbot.ipynb), contains a notebook-based version of the retrieval and conversation flow.

## Example Questions and Answers

These examples show the expected response style based on the content indexed from the Talentica site.

1. **Q: Who is the founder of Talentica?**
   - **A:** Nitin and Manjusha.
   - **Source:** [About Talentica | Team, Recent Awards & Achievements](https://www.talentica.com/about-us/)
2. **Q: How many products has it shipped?**
   - **A:** 200+ products have been shipped.
   - **Source:** [Software Product Development Company & Engineering Experts](https://www.talentica.com/)
3. **Q: When was it founded?**
   - **A:** 2003.
   - **Source:** [About Talentica | Team, Recent Awards & Achievements](https://www.talentica.com/about-us/)
4. **Q: What sets Talentica apart?**
   - **A:** Startup velocity with enterprise discipline, the intersection of product engineering and AI, and elite talent amplified by AI.
   - **Sources:** [About Talentica | Team, Recent Awards & Achievements](https://www.talentica.com/about-us/); [Software Product Development Company & Engineering Experts](https://www.talentica.com/)
5. **Q: What is Infosys?**
   - **A:** Sorry, I don't know.
   - This is outside the information indexed for this RAG app.
