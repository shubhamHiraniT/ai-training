from dotenv import load_dotenv
import os
import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentInterface,
    AgentCard,
    AgentSkill,
)
from a2a.helpers import new_text_message
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes

from ai_training.a2a_exercise import ProviderAgent

class ProviderAgentExecutor(AgentExecutor):
    """This is an agent for giving questions and answers related to talentica."""
    
    def __init__(self) -> None:
        # Don't await in __init__ - it's not async
        self.agent = None
    
    async def _ensure_initialized(self) -> None:
        """Lazy initialization of the agent."""
        if self.agent is None:
            self.agent = await ProviderAgent().initialize()
    
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        await self._ensure_initialized()
        
        prompt = context.get_user_input()
        response = await self.agent.answer_query(prompt)
        await event_queue.enqueue_event(new_text_message(response))
    
    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        pass

def main():
    print("Running Healthcare Provider Agent")
    load_dotenv()
    
    HOST = os.environ.get("AGENT_HOST", "localhost")
    PORT = int(os.environ.get("PROVIDER_AGENT_PORT", 9997))
    
    skill = AgentSkill(
        id="answer_talentica_questions",
        name="Answers talentica questions",
        description="Answers question related to talentica compant.",
        tags=["talentica", "rag"],
        examples=[
            "Who founded talentica?",
            "What is the domain talentica works?.",
        ],
    )
    
    agent_card = AgentCard(
        name="QuestionAnswerAgent",
        description="An agent that can find the answer from knowledgebase and provides answer.",
        # url=f"http://{HOST}:{PORT}/",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                protocol_version="1.0",
                url=f"http://{HOST}:{PORT}/api/v1/jsonrpc/",
            )
        ],

        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=False),
        skills=[skill],
    )
    
    request_handler = DefaultRequestHandler(
        agent_executor=ProviderAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card
    )


    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],  # Lock this to your frontend URL in production
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization", "A2A-Version"],
        )
    ]

    routes = []
    # A2A Agent Card routes
    routes.extend(create_agent_card_routes(agent_card))
    # JSON-RPC routes
    routes.extend(create_jsonrpc_routes(request_handler, rpc_url='/api/v1/jsonrpc/'))


    
    server = Starlette(routes=routes, middleware=middleware)
    
    uvicorn.run(server, host=HOST, port=PORT)
    
if __name__ == "__main__":
    main()