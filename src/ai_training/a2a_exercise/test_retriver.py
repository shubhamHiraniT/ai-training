from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from operator import itemgetter
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

embeddings = OllamaEmbeddings(model="qwen3-embedding")
vectore_store = Chroma(collection_name="a2a_agent", embedding_function=embeddings, persist_directory="./a2a_agent_data")

retriever = vectore_store.as_retriever(search_type="similarity", search_kwargs={"k":10})

# docs = retriever.invoke("talentica")
docs = vectore_store.get(include=["documents", "metadatas"], limit=100)

print(docs)