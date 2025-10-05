import asyncio
from pathlib import Path
import uuid
from mcp.server.fastmcp import FastMCP
from pydantic import Field
from mcp_tts_server.openai_tts import (
    TtsRequest,
    get_speech_from_request,
)


class FullRequest(TtsRequest):
    output_path: Path = Field(
        default_factory=lambda: Path(str(uuid.uuid4())),
        description="Path of the file to save the speech to. If not provided, a random UUID will be used.",
    )


mcp = FastMCP("TTS")


@mcp.tool()
async def generate_speeches(inputs: list[FullRequest]) -> list[Path]:
    """
    Generates speeches from a list of FullRequest objects.
    Speeches are processed asynchronously.
    """

    async def process_single(input: FullRequest):
        request = TtsRequest(**input.model_dump(exclude={"output_path"}))
        with open(input.output_path, "wb") as f:
            _ = await get_speech_from_request(request, f)
        return input.output_path

    return await asyncio.gather(*[process_single(input) for input in inputs])


def main() -> None:
    """Run main entrypoint."""
    mcp.run()


if __name__ == "__main__":
    main()
