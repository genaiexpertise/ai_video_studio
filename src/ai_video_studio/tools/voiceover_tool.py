import os
import json
from pathlib import Path
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class VoiceoverInput(BaseModel):
    script: str = Field(..., description="The full narration/voiceover script text to convert to speech.")
    voice: str = Field(
        default="nova",
        description=(
            "Voice to use for TTS. Options: alloy, echo, fable, onyx, nova, shimmer. "
            "Default is 'nova' (warm, clear female voice)."
        ),
    )
    output_filename: str = Field(
        default="voiceover.mp3",
        description="Output filename for the audio file (e.g. 'voiceover.mp3').",
    )


class VoiceoverTool(BaseTool):
    name: str = "generate_voiceover"
    description: str = (
        "Converts a narration script into a professional MP3 voiceover audio file using OpenAI TTS. "
        "Returns the local file path of the generated audio. "
        "Use this after the narration script is finalized. "
        "Input must include: script (str), optionally voice (str) and output_filename (str)."
    )
    args_schema: type[BaseModel] = VoiceoverInput

    def _run(self, script: str, voice: str = "nova", output_filename: str = "voiceover.mp3") -> str:
        output_dir = Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / output_filename

        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            # Graceful fallback
            fallback_info = {
                "status": "placeholder",
                "reason": "OPENAI_API_KEY not set — skipping real TTS generation",
                "script_preview": script[:200],
                "voice": voice,
                "output_path": str(out_path),
            }
            placeholder_path = output_dir / "voiceover_placeholder.json"
            placeholder_path.write_text(json.dumps(fallback_info, indent=2))
            return (
                f"[PLACEHOLDER] No OPENAI_API_KEY — voiceover info saved to {placeholder_path}. "
                f"Script preview: {script[:100]}..."
            )

        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=openai_key)

            # OpenAI TTS supports up to 4096 chars per call; split if longer
            max_chars = 4096
            segments = [script[i : i + max_chars] for i in range(0, len(script), max_chars)]

            if len(segments) == 1:
                response = client.audio.speech.create(
                    model="tts-1",
                    voice=voice,
                    input=script,
                    response_format="mp3",
                )
                response.stream_to_file(str(out_path))
            else:
                # Multiple segments — concatenate raw bytes
                audio_bytes = b""
                for segment in segments:
                    resp = client.audio.speech.create(
                        model="tts-1",
                        voice=voice,
                        input=segment,
                        response_format="mp3",
                    )
                    audio_bytes += resp.content
                out_path.write_bytes(audio_bytes)

            size_kb = out_path.stat().st_size // 1024
            return f"{out_path} ({size_kb} KB, voice={voice})"

        except ImportError:
            return "[ERROR] openai package not installed. Run: pip install openai"
        except Exception as exc:
            error_path = output_dir / "voiceover_error.json"
            error_path.write_text(json.dumps({"error": str(exc)}, indent=2))
            return f"[ERROR] OpenAI TTS failed: {exc}. Details saved to {error_path}"


generate_voiceover = VoiceoverTool()