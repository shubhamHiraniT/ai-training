import asyncio
import sys
import os
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

llm_model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

# SERVER_DIR = r"C:\Users\shubham.hirani\Downloads\weather-mcp\weather"
# SERVER_SCRIPT = os.path.join(SERVER_DIR, "weather.py")


SERVER_DIR = Path(r"C:\Users\shubham.hirani\ai-training\src\ai_training\mcp_exercise")
SERVER_PYTHON = SERVER_DIR / ".venv" / "Scripts" / "python.exe"
SERVER_SCRIPT = SERVER_DIR / "weather_mcp_server.py"

async def main():
    client = MultiServerMCPClient(
        {   
            "weather": {
                "transport": "stdio",
                "command": str(SERVER_PYTHON),
                "args": [str(SERVER_SCRIPT)],
                "cwd": str(SERVER_DIR),
            }
        }
    )

    # Loads MCP tools as async LangChain BaseTool objects
    tools = await client.get_tools()

    print(tools)

    # Pass your model string or initialized chat model (e.g., ChatOllama)
    # agent = create_agent(model=llm_model, tools=tools)

    # response = await agent.ainvoke(
    #     {"messages": [{"role": "user", "content": "What is weather in San fransisco?"}]}
    # )
    # print(response["messages"][-1].content)

    blobs = await client.get_resources(
        "weather",
        uris=[f"users://1/profile"],
    )
    print(blobs[0].as_string())

if __name__ == "__main__":
    asyncio.run(main())
