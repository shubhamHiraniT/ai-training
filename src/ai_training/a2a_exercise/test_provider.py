from ai_training.a2a_exercise import ProviderAgent
import asyncio

async def main():
    agent = await ProviderAgent().initialize()
    result = await agent.answer_query("What is talentica?")

    print(result)

if __name__ == "__main__":
    asyncio.run(main())