#!/usr/bin/env python3
"""
AI Video Studio — Main entry point for crewAI.

Entry-point functions are registered in pyproject.toml:
  ai_video_studio = "ai_video_studio.main:run"
  train           = "ai_video_studio.main:train"
  replay          = "ai_video_studio.main:replay"
  test            = "ai_video_studio.main:test"
  run_with_trigger = "ai_video_studio.main:run_with_trigger"
"""

import sys
from pathlib import Path
from ai_video_studio.crew import VideoCrew

# Default inputs when running the crew
DEFAULT_INPUTS = {
    "topic": "The future of robotics and AI",
}


def run() -> None:
    """Kick off the video production crew with default or CLI-supplied topic."""
    inputs = dict(DEFAULT_INPUTS)

    # Allow overriding topic from CLI: python -m ai_video_studio.main "My Topic"
    if len(sys.argv) > 1:
        inputs["topic"] = " ".join(sys.argv[1:])

    # Ensure output directory exists
    Path("output").mkdir(parents=True, exist_ok=True)
    Path("output/scenes").mkdir(parents=True, exist_ok=True)
    Path("output/thumbnails").mkdir(parents=True, exist_ok=True)

    print(f"\n🎬 AI Video Studio — producing video on: '{inputs['topic']}'\n")
    VideoCrew().crew().kickoff(inputs=inputs)


def train() -> None:
    """Train the crew for a given number of iterations."""
    inputs = dict(DEFAULT_INPUTS)
    try:
        n_iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 3
        filename = sys.argv[2] if len(sys.argv) > 2 else "training_results.pkl"
    except (IndexError, ValueError):
        n_iterations = 3
        filename = "training_results.pkl"

    print(f"\n🎓 Training crew for {n_iterations} iteration(s)...")
    VideoCrew().crew().train(
        n_iterations=n_iterations,
        filename=filename,
        inputs=inputs,
    )


def replay() -> None:
    """Replay the crew from a specific task ID."""
    task_id = sys.argv[1] if len(sys.argv) > 1 else None
    if not task_id:
        print("Usage: replay <task_id>")
        sys.exit(1)

    print(f"\n🔁 Replaying from task: {task_id}")
    VideoCrew().crew().replay(task_id=task_id)


def test() -> None:
    """Test the crew execution and return the results."""
    inputs = dict(DEFAULT_INPUTS)
    try:
        n_iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 1
        openai_model = sys.argv[2] if len(sys.argv) > 2 else "gpt-4o-mini"
    except (IndexError, ValueError):
        n_iterations = 1
        openai_model = "gpt-4o-mini"

    print(f"\n🧪 Testing crew for {n_iterations} iteration(s)...")
    VideoCrew().crew().test(
        n_iterations=n_iterations,
        openai_model_name=openai_model,
        inputs=inputs,
    )


def run_with_trigger() -> None:
    """Run with an external trigger/webhook payload (future use)."""
    print("\n🚀 run_with_trigger called — defaulting to standard run")
    run()