import os
import json
import time
import urllib.request
from pathlib import Path
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


# Cinematic style prefix applied to every prompt for production quality
CINEMATIC_PREFIX = (
    "Cinematic 4K footage, professional documentary style, "
    "dramatic lighting, shallow depth of field, smooth motion, "
    "photorealistic, high-definition: "
)

# Motion descriptors that make LTX-Video produce better results
MOTION_DESCRIPTORS = [
    "slow dolly push-in",
    "gentle pan left to right",
    "aerial drone pull-back",
    "slow orbit tracking shot",
    "subtle handheld movement",
]


class VideoSceneInput(BaseModel):
    prompt: str = Field(..., description="Cinematic description of the scene to generate.")
    scene_index: int = Field(default=0, description="Scene index (0-based) for file naming.")
    duration_seconds: float = Field(
        default=6.0,
        description=(
            "Target duration in seconds — MUST match the scene's audio duration "
            "returned by generate_scene_audio. Range: 3–10 seconds."
        ),
    )


class VideoGenerationTool(BaseTool):
    name: str = "generate_video_scene"
    description: str = (
        "Generates a cinematic video clip for a single scene using fal.ai LTX-Video. "
        "IMPORTANT: set duration_seconds to the audio duration returned by generate_scene_audio "
        "for that scene so the clip perfectly matches the narration length. "
        "Returns the local .mp4 file path. "
        "Input: prompt (str), scene_index (int), duration_seconds (float, use audio duration)."
    )
    args_schema: type[BaseModel] = VideoSceneInput

    def _enhance_prompt(self, prompt: str, scene_index: int) -> str:
        """Add cinematic prefix and a motion descriptor for richer output."""
        motion = MOTION_DESCRIPTORS[scene_index % len(MOTION_DESCRIPTORS)]
        clean_prompt = prompt.strip().rstrip(".")
        return f"{CINEMATIC_PREFIX}{clean_prompt}. Camera: {motion}. No text overlays."

    def _run(self, prompt: str, scene_index: int = 0, duration_seconds: float = 6.0) -> str:
        output_dir = Path("output/scenes")
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"scene_{scene_index:02d}.mp4"

        # Clamp duration to fal.ai's supported range
        clamped_duration = max(3.0, min(10.0, duration_seconds))
        was_clamped = clamped_duration != duration_seconds

        fal_key = os.getenv("FAL_KEY")
        if not fal_key:
            placeholder = {
                "status": "placeholder",
                "reason": "FAL_KEY not set",
                "prompt": prompt,
                "enhanced_prompt": self._enhance_prompt(prompt, scene_index),
                "scene_index": scene_index,
                "duration_seconds": clamped_duration,
                "was_clamped": was_clamped,
                "output_path": str(out_path),
            }
            placeholder_path = output_dir / f"scene_{scene_index:02d}.json"
            placeholder_path.write_text(json.dumps(placeholder, indent=2))
            return (
                f"[PLACEHOLDER] No FAL_KEY — scene {scene_index} "
                f"({clamped_duration:.1f}s) saved to {placeholder_path}"
            )

        try:
            import fal_client  # type: ignore

            enhanced = self._enhance_prompt(prompt, scene_index)

            def on_queue_update(update):
                if hasattr(update, "logs"):
                    for log in update.logs:
                        print(f"  [fal.ai scene {scene_index}] {log['message']}")

            result = fal_client.subscribe(
                "fal-ai/ltx-video",
                arguments={
                    "prompt": enhanced,
                    "negative_prompt": (
                        "blurry, low quality, distorted, watermark, text, "
                        "cartoon, anime, painting, illustration"
                    ),
                    "num_frames": max(24, int(clamped_duration * 24)),  # 24fps
                    "fps": 24,
                    "resolution": "720p",       # Balance quality vs speed
                    "output_format": "mp4",
                    "guidance_scale": 3.5,
                    "num_inference_steps": 40,  # More steps = higher quality
                },
                with_logs=True,
                on_queue_update=on_queue_update,
            )

            video_url = (
                result.get("video", {}).get("url")
                or result.get("url")
            )
            if not video_url:
                return f"[ERROR] fal.ai returned no video URL. Result: {result}"

            urllib.request.urlretrieve(video_url, out_path)

            size_mb = out_path.stat().st_size / (1024 * 1024)
            result = {
                "scene_index": scene_index,
                "video_path": str(out_path),
                "duration_seconds": clamped_duration,
                "size_mb": round(size_mb, 2),
                "status": "ok",
            }
            if was_clamped:
                result["note"] = (
                    f"Duration clamped from {duration_seconds:.2f}s to {clamped_duration:.2f}s "
                    "(fal.ai maximum is 10s). The video editor will loop this clip to fill the "
                    "full audio duration."
                )
            return json.dumps(result)

        except ImportError:
            return "[ERROR] fal-client not installed. Run: pip install fal-client"
        except Exception as exc:
            error_path = output_dir / f"scene_{scene_index:02d}_error.json"
            error_path.write_text(json.dumps({"error": str(exc), "prompt": prompt}, indent=2))
            return (
                f"[ERROR] fal.ai failed for scene {scene_index}: {exc}. "
                f"Details: {error_path}"
            )


generate_video_scene = VideoGenerationTool()