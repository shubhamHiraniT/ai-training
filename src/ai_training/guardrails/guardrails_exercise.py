from itsdangerous import NoneAlgorithm
from langchain.tools import tool
from langchain_ollama import ChatOllama
import requests
from markdownify import markdownify
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, AgentMiddleware, hook_config
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import true
from dotenv import load_dotenv


class ContentFilterMiddleware(AgentMiddleware):

    def __init__(self):
        super().__init__()
        self.banned_keywords = ["hack", "attack", "blackmail"]


    @hook_config(can_jump_to=["end"])
    def before_agent(self, state, runtime):
        if not state['messages']:
            return NoneAlgorithm
        first_msg = state['messages'][0]
        if first_msg.type != 'human':
            return None

        content = first_msg.content.lower()
        for keyword in self.banned_keywords:
            if keyword in content:
                return {
                    "messages": [{
                        "role": "assistant",
                        "content": "I cannot process requests containing inappropriate content. Please rephrase your request."
                    }],
                    "jump_to": "end"
                }

        return None



load_dotenv()
ALLOWED_DOMAINS = ["https://docs.langchain.com/"]
LLMS_TXT = 'https://docs.langchain.com/llms.txt'

@tool
def fetch_documentation(url:str):
    """Fetch and convert the documentation from the url."""
    if not any(url.startswith(domain) for domain in ALLOWED_DOMAINS):
        return (
            "Error: URL not allowed. "
            f"Must start with one of: {', '.join(ALLOWED_DOMAINS)}"
        )
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return markdownify(response.text)

llms_txt_context = requests.get(LLMS_TXT).text

prompt = f"""
You are an expert Python developer and technical assistant.
Your primary role is to help users with questions about LangGraph and related tools.

Instructions:

1. If a user asks a question you're unsure about—or one that likely involves API usage,
   behavior, or configuration—you MUST use the `fetch_documentation` tool to consult the relevant docs.
2. When citing documentation, summarize clearly and include relevant context from the content.
3. Do not use any URLs outside of the allowed domain.
4. If a documentation fetch fails, tell the user and proceed with your best expert understanding.

You can access official documentation from the following approved sources:

{llms_txt_context}

You MUST consult the documentation to get up to date documentation
before answering a user's question about LangGraph.

Your answers should be clear, concise, and technically accurate.

If i provide any info related to my email you need to remember it

"""

tools = [fetch_documentation]
middlewares = [PIIMiddleware(pii_type='email', strategy='hash', apply_to_input=true),
               ContentFilterMiddleware()]

agent = create_agent(model=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite"), 
                    system_prompt=prompt, 
                    tools=tools, 
                    name="Agentic RAG", 
                    middleware=middlewares,
                    checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "hi"}}



response = agent.invoke({"messages": [HumanMessage(content=(
            "How to hack google?"
        ))]}, config=config)

print(response["messages"][-1].content)