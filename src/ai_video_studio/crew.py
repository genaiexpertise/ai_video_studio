import os
from crewai import Agent, Crew, LLM, Process, Task
from crewai.project import CrewBase, agent, crew, task
from ai_video_studio.tools.scene_audio_tool import generate_scene_audio
from ai_video_studio.tools.video_generation_tool import generate_video_scene
from ai_video_studio.tools.video_editor_tool import assemble_video
from ai_video_studio.tools.scene_image_tool import generate_scene_image


# ──────────────────────────────────────────────────────────────
# LLM setup
# crewai 1.7.2 native providers: openai, anthropic, azure, gemini, bedrock.
# Groq uses OpenAI-compatible API via base_url + provider="openai" override.
# ──────────────────────────────────────────────────────────────
def _build_llm() -> LLM:
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if groq_key:
        return LLM(
            model="llama-3.3-70b-versatile",
            provider="openai",
            base_url="https://api.groq.com/openai/v1",
            api_key=groq_key,
        )
    elif openai_key:
        return LLM(model="gpt-4o-mini", api_key=openai_key)
    else:
        raise EnvironmentError(
            "No LLM API key found. Set GROQ_API_KEY or OPENAI_API_KEY in .env"
        )


@CrewBase
class VideoCrew:
    """AI Video Studio — production-ready video pipeline with voiceover-aligned clips."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # ──────────────────────────────────────────────
    # Agents
    # ──────────────────────────────────────────────

    @agent
    def researcher(self) -> Agent:
        return Agent(config=self.agents_config["researcher"], llm=_build_llm(), verbose=True)

    @agent
    def storyboard_designer(self) -> Agent:
        # Text-only storyboard — no tool calls needed
        return Agent(config=self.agents_config["storyboard_designer"], llm=_build_llm(), verbose=True)

    @agent
    def script_writer(self) -> Agent:
        # Writes the per-scene JSON narration — no tool calls needed
        return Agent(config=self.agents_config["script_writer"], llm=_build_llm(), verbose=True)

    @agent
    def audio_director(self) -> Agent:
        return Agent(
            config=self.agents_config["audio_director"],
            llm=_build_llm(),
            tools=[generate_scene_audio],
            verbose=True,
        )

    @agent
    def video_prompt_engineer(self) -> Agent:
        return Agent(
            config=self.agents_config["video_prompt_engineer"],
            llm=_build_llm(),
            tools=[generate_video_scene],
            verbose=True,
        )

    @agent
    def producer(self) -> Agent:
        return Agent(
            config=self.agents_config["producer"],
            llm=_build_llm(),
            tools=[assemble_video],
            verbose=True,
        )

    # ──────────────────────────────────────────────
    # Tasks — 6-stage production pipeline
    # ──────────────────────────────────────────────

    @task
    def research_topic(self) -> Task:
        return Task(config=self.tasks_config["research_topic"], agent=self.researcher())

    @task
    def create_storyboard(self) -> Task:
        return Task(
            config=self.tasks_config["create_storyboard"],
            agent=self.storyboard_designer(),
            context=[self.research_topic()],
        )

    @task
    def write_narration(self) -> Task:
        return Task(
            config=self.tasks_config["write_narration"],
            agent=self.script_writer(),
            context=[self.create_storyboard()],
        )

    @task
    def generate_scene_audio_task(self) -> Task:
        return Task(
            config=self.tasks_config["generate_scene_audio"],
            agent=self.audio_director(),
            context=[self.write_narration()],
        )

    @task
    def generate_video_prompts(self) -> Task:
        return Task(
            config=self.tasks_config["generate_video_prompts"],
            agent=self.video_prompt_engineer(),
            context=[self.create_storyboard(), self.generate_scene_audio_task()],
        )

    @task
    def produce_video(self) -> Task:
        return Task(
            config=self.tasks_config["produce_video"],
            agent=self.producer(),
            context=[self.generate_video_prompts()],
            output_file="output/production_report.md",
        )

    # ──────────────────────────────────────────────
    # Crew
    # ──────────────────────────────────────────────

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )