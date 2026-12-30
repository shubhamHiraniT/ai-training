import asyncio
import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_stream_response_text, new_text_message
from a2a.types import Role, SendMessageRequest

async def main() -> None:
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
    client = await create_client(
        "http://localhost:9997",
        client_config=ClientConfig(streaming=False, httpx_client=http_client),
    )
    try:
        msg = new_text_message("what is talentica?", role=Role.ROLE_USER)
        async for item in client.send_message(SendMessageRequest(message=msg)):
            print(get_stream_response_text(item))
    finally:
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())
