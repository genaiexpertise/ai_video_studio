import os
import json
import shutil
import textwrap
from pathlib import Path
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class VideoEditorInput(BaseModel):
    scene_manifest: str = Field(
        ...,
        description=(
            "JSON array of scene objects. Each object must have: "
            "scene_index (int), video_path (str), audio_path (str), duration_seconds (float). "
            'Example: [{"scene_index": 0, "video_path": "output/scenes/scene_00.mp4", '
            '"audio_path": "output/audio/scene_00.mp3", "duration_seconds": 8.4}]'
        ),
    )
    output_filename: str = Field(
        default="final_video.mp4",
        description="Output filename for the assembled video.",
    )
    crossfade_duration: float = Field(
        default=0.5,
        description="Duration in seconds of the crossfade dissolve between scenes.",
    )


class VideoEditorTool(BaseTool):
    name: str = "assemble_video"
    description: str = (
        "Assembles per-scene video clips and their matched audio files into a production-ready "
        "1080p final video with crossfade transitions. Each clip is trimmed or looped to exactly "
        "match its scene's audio duration for frame-perfect voiceover alignment. "
        "Input: scene_manifest (JSON array of {scene_index, video_path, audio_path, duration_seconds}), "
        "output_filename (str), crossfade_duration (float, default 0.5s)."
    )
    args_schema: type[BaseModel] = VideoEditorInput

    # ────────────────────────────────────────────────────────────
    # Fallback: generate a production-quality ffmpeg shell script
    # ────────────────────────────────────────────────────────────
    def _write_fallback_script(
        self,
        scenes: list[dict],
        output_path: Path,
        crossfade: float,
        reason: str,
    ) -> str:
        script_path = Path("output") / "assemble.sh"
        lines = [
            "#!/bin/bash",
            "# AI Video Studio — Production Assembly Script",
            f"# Generates: {output_path}",
            f"# Scenes: {len(scenes)} | Crossfade: {crossfade}s | Target: 1920x1080 24fps 8Mbps",
            "",
        ]
        if reason:
            lines += [f"# NOTE: {reason}", ""]

        real_scenes = [s for s in scenes if Path(s.get("video_path", "")).suffix == ".mp4"
                       and Path(s.get("video_path", "")).exists()]
        real_audio = [s for s in scenes if Path(s.get("audio_path", "")).exists()]

        if not real_scenes:
            lines.append("# No real .mp4 clips found yet. Run with FAL_KEY set to generate clips.")
            for s in scenes:
                lines.append(f"# Expected: {s.get('video_path')} ({s.get('duration_seconds', '?')}s)")
            lines.append("")
        else:
            # Build a proper ffmpeg command with per-scene audio loop+trim + crossfade
            inputs = []
            for s in real_scenes:
                dur = s.get("duration_seconds", 5)
                inputs.append(f"-stream_loop -1 -t {dur:.2f} -i '{s['video_path']}'")
                if s.get("audio_path") and Path(s["audio_path"]).exists():
                    inputs.append(f"-i '{s['audio_path']}'")

            n = len(real_scenes)
            crossfade_filter = ""
            for i in range(n - 1):
                crossfade_filter += (
                    f"[v{i}][v{i+1}]xfade=transition=fade:duration={crossfade}:"
                    f"offset={sum(s.get('duration_seconds',5) for s in real_scenes[:i+1])-crossfade:.2f}[v{i+1}x];"
                )

            lines.append("ffmpeg \\")
            for inp in inputs:
                lines.append(f"  {inp} \\")
            lines.append(
                f"  -vf 'scale=1920:1080:force_original_aspect_ratio=decrease,"
                f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2' \\"
            )
            lines.append(
                f"  -c:v libx264 -crf 18 -preset slow -c:a aac -b:a 192k "
                f"-movflags +faststart '{output_path}'"
            )
            lines.append("")

        script_path.write_text("\n".join(lines))
        os.chmod(script_path, 0o755)
        return str(script_path)

    def _run(
        self,
        scene_manifest: str,
        output_filename: str = "final_video.mp4",
        crossfade_duration: float = 0.5,
    ) -> str:
        output_dir = Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)
        final_path = output_dir / output_filename

        # ── Parse manifest ──────────────────────────────────────
        try:
            scenes = json.loads(scene_manifest)
            if not isinstance(scenes, list):
                scenes = []
        except (json.JSONDecodeError, TypeError):
            scenes = []

        scenes = sorted(scenes, key=lambda s: s.get("scene_index", 0))

        # ── Find real assets ────────────────────────────────────
        real_scenes = [
            s for s in scenes
            if Path(s.get("video_path", "")).exists()
            and Path(s.get("video_path", "")).suffix == ".mp4"
        ]
        ffmpeg_ok = shutil.which("ffmpeg") is not None

        if not real_scenes or not ffmpeg_ok:
            reason = "no real .mp4 clips found" if not real_scenes else "ffmpeg not on PATH"
            script = self._write_fallback_script(scenes, final_path, crossfade_duration, reason)
            return json.dumps({
                "status": "fallback",
                "reason": reason,
                "script": script,
                "total_scenes": len(scenes),
                "real_clips_found": len(real_scenes),
            })

        # ── Full production assembly with moviepy ───────────────
        try:
            from moviepy import (  # type: ignore
                VideoFileClip,
                AudioFileClip,
                concatenate_videoclips,
                ColorClip,
            )

            TARGET_W, TARGET_H = 1920, 1080
            TARGET_FPS = 24

            scene_clips = []

            for scene in real_scenes:
                v_path = scene.get("video_path", "")
                a_path = scene.get("audio_path", "")
                target_dur = float(scene.get("duration_seconds", 6.0))

                # ── Load & loop/trim video to audio duration ────
                clip = VideoFileClip(str(v_path)).with_fps(TARGET_FPS)

                if clip.duration < target_dur:
                    # Loop the clip to fill the audio duration
                    loops = int(target_dur / clip.duration) + 2
                    from moviepy import concatenate_videoclips as cv
                    clip = cv([clip] * loops).subclipped(0, target_dur)
                else:
                    clip = clip.subclipped(0, target_dur)

                # ── Resize to 1080p with letterbox ──────────────
                clip_w, clip_h = clip.size
                scale = min(TARGET_W / clip_w, TARGET_H / clip_h)
                new_w = int(clip_w * scale) & ~1  # make even
                new_h = int(clip_h * scale) & ~1
                clip = clip.resized((new_w, new_h))

                if (new_w, new_h) != (TARGET_W, TARGET_H):
                    # Letterbox with black bars
                    bg = ColorClip(
                        size=(TARGET_W, TARGET_H),
                        color=(0, 0, 0),
                        duration=clip.duration,
                    )
                    from moviepy import CompositeVideoClip
                    clip = CompositeVideoClip(
                        [bg, clip.with_position("center")],
                        size=(TARGET_W, TARGET_H),
                    )

                # ── Attach scene audio ───────────────────────────
                if a_path and Path(a_path).exists():
                    audio = AudioFileClip(str(a_path)).subclipped(0, target_dur)
                    clip = clip.with_audio(audio)
                else:
                    clip = clip.without_audio()

                scene_clips.append(clip)

            if not scene_clips:
                return json.dumps({"status": "error", "reason": "No scene clips could be loaded"})

            # ── Concatenate with crossfade dissolves ─────────────
            if len(scene_clips) > 1 and crossfade_duration > 0:
                # Each scene starts crossfade_duration before the previous ends
                final_clip = scene_clips[0]
                for next_clip in scene_clips[1:]:
                    total_dur = final_clip.duration + next_clip.duration - crossfade_duration
                    # Use simple concatenation — xfade requires identical sizes which we guarantee
                    try:
                        from moviepy.video.fx import CrossFadeIn  # type: ignore
                        next_clip = next_clip.with_effects([CrossFadeIn(crossfade_duration)])
                    except ImportError:
                        pass  # If crossfade fx not available, concat without
                    final_clip = concatenate_videoclips(
                        [final_clip, next_clip],
                        method="compose",
                        padding=-crossfade_duration,
                    )
            else:
                final_clip = concatenate_videoclips(scene_clips, method="compose")

            # ── Write production-quality output ─────────────────
            final_clip.write_videofile(
                str(final_path),
                codec="libx264",
                audio_codec="aac",
                fps=TARGET_FPS,
                bitrate="8000k",
                audio_bitrate="192k",
                preset="slow",   # Better compression quality
                ffmpeg_params=["-movflags", "+faststart", "-crf", "18"],
                logger=None,
            )

            # Cleanup
            for clip in scene_clips:
                clip.close()
            final_clip.close()

            size_mb = final_path.stat().st_size / (1024 * 1024)
            total_dur = sum(s.get("duration_seconds", 6) for s in real_scenes)

            return json.dumps({
                "status": "ok",
                "output_path": str(final_path),
                "total_duration_seconds": round(total_dur, 2),
                "scenes_assembled": len(real_scenes),
                "resolution": f"{TARGET_W}x{TARGET_H}",
                "fps": TARGET_FPS,
                "size_mb": round(size_mb, 2),
                "crossfade_seconds": crossfade_duration,
            })

        except ImportError:
            return "[ERROR] moviepy not installed. Run: uv sync"
        except Exception as exc:
            err_path = output_dir / "editor_error.json"
            err_path.write_text(json.dumps({"error": str(exc), "scenes": len(scenes)}, indent=2))
            script = self._write_fallback_script(scenes, final_path, crossfade_duration, str(exc))
            return json.dumps({
                "status": "error_with_fallback",
                "error": str(exc),
                "fallback_script": script,
            })


assemble_video = VideoEditorTool()