from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", disable_streaming=True)
streaming_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", streaming=True)
# llm = ChatOllama(model="qwen3:4b", disable_streaming=True)
# streaming_llm = ChatOllama(model="qwen3:4b", streaming=True)
# llm= ChatOpenAI(model="gpt-6-luna", disable_streaming=True)
# streaming_llm= ChatOpenAI(model="gpt-6-luna", streaming=True)