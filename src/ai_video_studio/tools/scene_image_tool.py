import os
import json
import urllib.request
from pathlib import Path
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class SceneImageInput(BaseModel):
    prompt: str = Field(..., description="Visual description of the scene to generate a reference image for.")
    scene_index: int = Field(default=0, description="Scene index number used for file naming.")
    style: str = Field(
        default="cinematic, 4K, dramatic lighting, documentary style",
        description="Style suffix appended to the prompt for image generation.",
    )


class SceneImageTool(BaseTool):
    name: str = "generate_scene_image"
    description: str = (
        "Generates a reference/thumbnail image for a storyboard scene using DALL-E 3. "
        "Useful for the storyboard designer to visualize scenes before generating video. "
        "Returns the local path to the saved PNG image. "
        "Input: prompt (str), scene_index (int), style (str, optional)."
    )
    args_schema: type[BaseModel] = SceneImageInput

    def _run(
        self,
        prompt: str,
        scene_index: int = 0,
        style: str = "cinematic, 4K, dramatic lighting, documentary style",
    ) -> str:
        output_dir = Path("output/thumbnails")
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"scene_{scene_index:02d}.png"

        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            placeholder = {
                "status": "placeholder",
                "reason": "OPENAI_API_KEY not set",
                "prompt": prompt,
                "scene_index": scene_index,
            }
            p = out_path.with_suffix(".json")
            p.write_text(json.dumps(placeholder, indent=2))
            return f"[PLACEHOLDER] No OPENAI_API_KEY — scene {scene_index} thumbnail skipped. Info: {p}"

        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=openai_key)
            full_prompt = f"{prompt}, {style}"[:1000]

            response = client.images.generate(
                model="dall-e-3",
                prompt=full_prompt,
                n=1,
                size="1792x1024",
                quality="standard",
            )
            image_url = response.data[0].url
            urllib.request.urlretrieve(image_url, out_path)
            return str(out_path)

        except ImportError:
            return "[ERROR] openai package not installed. Run: pip install openai"
        except Exception as exc:
            return f"[ERROR] DALL-E 3 call failed for scene {scene_index}: {exc}"


generate_scene_image = SceneImageTool()
