# 🎬 AI Video Studio

An autonomous AI-powered video production pipeline built with [crewAI](https://crewai.com). A crew of specialized agents collaborates to research a topic, write a storyboard, generate narration, produce AI video clips, and assemble a final video — all automatically.

---

## How It Works

```
Topic Input
    │
    ▼
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Researcher │───▶│ Storyboard       │───▶│  Script Writer  │
│             │    │ Designer         │    │  (Narration +   │
│ deep-dives  │    │ (5 cinematic     │    │   TTS audio)    │
│ the topic   │    │  scenes)         │    └─────────────────┘
└─────────────┘    └──────────────────┘            │
                           │                       │
                           ▼                       │
               ┌───────────────────────┐           │
               │  Video Prompt         │           │
               │  Engineer             │           │
               │  (generates 5 clips   │           │
               │   via fal.ai)         │           │
               └───────────────────────┘           │
                           │                       │
                           └──────────┬────────────┘
                                      ▼
                          ┌────────────────────┐
                          │     Producer        │
                          │  (assembles final   │
                          │   video + report)   │
                          └────────────────────┘
                                      │
                                      ▼
                             output/final_video.mp4
```

---

## Agents & Tools

| Agent                   | Role                                  | Tools                                     |
| ----------------------- | ------------------------------------- | ----------------------------------------- |
| **Researcher**          | Deeply researches the topic           | —                                         |
| **Storyboard Designer** | Creates 5 cinematic scenes            | `generate_scene_image` (DALL-E 3)         |
| **Script Writer**       | Writes narration & generates audio    | `generate_voiceover` (OpenAI TTS)         |
| **Prompt Engineer**     | Converts scenes to AI video clips     | `generate_video_scene` (fal.ai LTX-Video) |
| **Producer**            | Assembles all assets into final video | `assemble_video` (moviepy + ffmpeg)       |

---

## Installation

### Prerequisites

- Python 3.10–3.13
- [uv](https://docs.astral.sh/uv/) package manager
- [ffmpeg](https://ffmpeg.org/) (for video assembly)

```bash
# Install uv (if not already installed)
pip install uv

# Install ffmpeg (macOS)
brew install ffmpeg

# Install project dependencies
cd ai_video_studio
uv sync
```

---

## Configuration

Copy your API keys into `.env`:

```env
# LLM for agent reasoning (required)
MODEL=groq/gemma2-9b-it
GROQ_API_KEY=your_groq_api_key

# AI video generation (required for real clips)
FAL_KEY=your_fal_key          # https://fal.ai

# TTS voiceover + storyboard images (required for real audio/images)
OPENAI_API_KEY=your_openai_key  # https://platform.openai.com
```

> **Note:** All tools degrade gracefully without API keys. The pipeline will produce JSON manifests and a ready-to-run `output/assemble.sh` shell script so you can test the full crew flow without credits.

---

## Running

```bash
# Run with default topic ("The future of robotics and AI")
crewai run

# Run with a custom topic
uv run ai_video_studio "The history of space exploration"

# Other commands
uv run train    # Train the crew
uv run replay   # Replay from a specific task
uv run test     # Test crew execution
```

---

## Output Files

After a successful run, find your assets in `output/`:

```
output/
├── scenes/
│   ├── scene_00.mp4        # AI-generated video clip
│   ├── scene_01.mp4
│   └── ...
├── thumbnails/
│   ├── scene_00.png        # DALL-E storyboard images
│   └── ...
├── voiceover.mp3           # TTS narration audio
├── final_video.mp4         # ✅ Final assembled video
├── production_report.md    # Producer's summary
└── assemble.sh             # Fallback assembly script (if ffmpeg missing)
```

---

## Project Structure

```
ai_video_studio/
├── src/ai_video_studio/
│   ├── config/
│   │   ├── agents.yaml         # Agent definitions
│   │   └── tasks.yaml          # Task definitions
│   ├── tools/
│   │   ├── video_generation_tool.py   # fal.ai video generation
│   │   ├── voiceover_tool.py          # OpenAI TTS
│   │   ├── video_editor_tool.py       # moviepy assembly
│   │   └── scene_image_tool.py        # DALL-E 3 thumbnails
│   ├── crew.py                 # Crew & agent wiring
│   └── main.py                 # Entry-points
├── knowledge/
│   └── user_preference.txt
├── output/                     # Generated assets (gitignored)
├── .env                        # API keys (gitignored)
└── pyproject.toml
```

---

## Customizing

- **Change the topic:** Edit `DEFAULT_INPUTS` in `main.py` or pass a topic at the CLI
- **Change the voice:** Update the `voice` parameter in `voiceover_tool.py` (options: `alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`)
- **Change the video model:** Swap `fal-ai/ltx-video` in `video_generation_tool.py` for any fal.ai model (e.g. `fal-ai/hunyuan-video`)
- **Add more scenes:** Update the storyboard task description in `tasks.yaml`

---

## Support

- [crewAI Documentation](https://docs.crewai.com)
- [fal.ai Documentation](https://fal.ai/docs)
- [OpenAI TTS Documentation](https://platform.openai.com/docs/guides/text-to-speech)
- [MoviePy Documentation](https://zulko.github.io/moviepy/)
