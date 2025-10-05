from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pathlib import Path
from openai import AsyncOpenAI
from openai.types.audio import SpeechModel
from anyio import open_file
from io import BytesIO


VOICES = Literal[
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "sage",
    "shimmer",
    "verse",
    "marin",
    "cedar",
]
RESPONSE_FORMATS = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]


class InputParams(BaseModel):
    input_path: Path | None = Field(
        None,
        description="The path to the text file to generate audio for. The maximum length of the text is 4096 characters.",
    )
    input_text: str | None = Field(
        None,
        description="The text to generate audio for. The maximum length is 4096 characters.",
        max_length=4096,
    )

    @model_validator(mode="after")
    def validate_input_source(self):
        # input_path xor input_text needs to be set
        if (self.input_path is None) == (self.input_text is None):
            raise ValueError(
                "Exactly one of 'input_path' or 'input_text' must be provided"
            )
        return self


class TtsRequest(InputParams):
    model: SpeechModel = Field(
        "gpt-4o-mini-tts",
        description="One of the available [TTS models](https://platform.openai.com/docs/models#tts): `tts-1`, `tts-1-hd` or `gpt-4o-mini-tts`.",
    )

    voice: VOICES = Field(
        "alloy", description="The voice to use when generating the audio."
    )

    instructions: str = Field(
        "",
        description="Control the voice of your generated audio with additional instructions.",
    )

    response_format: RESPONSE_FORMATS = Field(
        "mp3", description="The format to audio in."
    )

    speed: float = Field(
        1.0,
        description="The speed of the generated audio. Select a value from `0.25` to `4.0`. `1.0` is the default.",
    )

    stream_format: Literal["sse", "audio"] = Field(
        "audio", description="The format to stream the audio in."
    )

    chunk_size: int | None = Field(
        4096, description="The size of the chunks to stream the audio in."
    )


async def get_file_text(filepath: Path) -> str:
    async with await open_file(filepath) as file:
        return await file.read()


async def get_speech_from_request(
    transcript_request: TtsRequest, bytesio: BytesIO
) -> BytesIO:
    args = transcript_request.model_dump()
    input_text = args.pop("input_text")
    input_path = args.pop("input_path")
    chunk_size = args.pop("chunk_size")
    if input_path is not None:
        input_text = await get_file_text(input_path)
    client = AsyncOpenAI()
    async with client.audio.speech.with_streaming_response.create(
        input=input_text,
        **args,
    ) as response:
        async for data in response.iter_bytes(chunk_size):
            _ = bytesio.write(data)
    return bytesio
