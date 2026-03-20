import os
import json
from pathlib import Path
from typing import Optional
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class SceneAudioInput(BaseModel):
    scenes_json: str = Field(
        ...,
        description=(
            'A JSON STRING containing an array of scene narration objects. '
            'Each object must have "scene_index" (int) and "text" (str). '
            'Pass the raw JSON string, NOT a dict or object. '
            'Example value: "[{\\"scene_index\\": 0, \\"text\\": \\"Narration here...\\"}]"'
        ),
    )
    voice: Optional[str] = Field(
        default="nova",
        description="TTS voice to use. Options: alloy, echo, fable, onyx, nova, shimmer. Default: nova.",
    )


class SceneAudioTool(BaseTool):
    name: str = "generate_scene_audio"
    description: str = (
        "Generates individual HD MP3 audio files for each scene narration using OpenAI TTS. "
        "Returns exact audio durations so video clips can be timed to match. "
        "REQUIRED INPUT: scenes_json must be a JSON string like: "
        "'[{\"scene_index\": 0, \"text\": \"Your narration here\"}]'. "
        "voice is optional (default: nova). "
        "Returns JSON array: [{\"scene_index\": 0, \"audio_path\": \"...\", \"duration_seconds\": 8.4}]"
    )
    args_schema: type[BaseModel] = SceneAudioInput

    def _get_audio_duration(self, audio_path: Path) -> float:
        """Get duration of an MP3 file using moviepy."""
        try:
            from moviepy import AudioFileClip  # type: ignore
            clip = AudioFileClip(str(audio_path))
            duration = float(clip.duration)
            clip.close()
            return round(duration, 2)
        except Exception:
            # Rough estimate: ~160 words/min → chars/500 ≈ seconds
            size_kb = audio_path.stat().st_size / 1024
            return round(size_kb / 16.0, 2)  # ~16 KB/sec for 128kbps mp3

    def _run(self, scenes_json: str, voice: str = "nova") -> str:
        output_dir = Path("output/audio")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Parse scene list
        try:
            scenes = json.loads(scenes_json)
            if not isinstance(scenes, list):
                return f"[ERROR] scenes_json must be a JSON array. Got: {type(scenes)}"
        except json.JSONDecodeError as e:
            return f"[ERROR] Invalid JSON in scenes_json: {e}"

        openai_key = os.getenv("OPENAI_API_KEY")
        results = []

        for scene in scenes:
            idx = scene.get("scene_index", 0)
            text = scene.get("text", "").strip()
            if not text:
                continue

            audio_path = output_dir / f"scene_{idx:02d}.mp3"

            if not openai_key:
                # Placeholder — estimate duration from word count
                word_count = len(text.split())
                estimated_duration = round(word_count / 2.7, 2)  # ~162 wpm
                placeholder = {
                    "status": "placeholder",
                    "reason": "OPENAI_API_KEY not set",
                    "text_preview": text[:80],
                    "estimated_duration": estimated_duration,
                }
                audio_path.with_suffix(".json").write_text(json.dumps(placeholder, indent=2))
                results.append({
                    "scene_index": idx,
                    "audio_path": str(audio_path),
                    "duration_seconds": estimated_duration,
                    "status": "placeholder",
                })
                continue

            try:
                from openai import OpenAI  # type: ignore
                client = OpenAI(api_key=openai_key)

                response = client.audio.speech.create(
                    model="tts-1-hd",         # HD quality for production
                    voice=voice,
                    input=text,
                    response_format="mp3",
                    speed=0.95,               # Slightly slower for clarity
                )
                response.stream_to_file(str(audio_path))

                duration = self._get_audio_duration(audio_path)
                results.append({
                    "scene_index": idx,
                    "audio_path": str(audio_path),
                    "duration_seconds": duration,
                    "status": "ok",
                })

            except Exception as exc:
                word_count = len(text.split())
                estimated_duration = round(word_count / 2.7, 2)
                results.append({
                    "scene_index": idx,
                    "audio_path": str(audio_path),
                    "duration_seconds": estimated_duration,
                    "status": f"error: {exc}",
                })

        return json.dumps(results, indent=2)


generate_scene_audio = SceneAudioTool()
