from typing import TypedDict
from pydantic import BaseModel,ConfigDict
from agents import Agent, Runner, ModelSettings, function_tool,trace
from dotenv import load_dotenv

load_dotenv()


class Task(TypedDict):
    id: int
    description: str


class ResearchPlanModel(BaseModel):
    tasks: list[Task]
    model_config=ConfigDict(
        extra="forbid")
    
@function_tool
def get_research_sources() -> list[str]:
    """Provides a list of research sources."""
    search_sources = [
        "Wikipedia",
        "Google",
        "YouTube",
    ]
    return search_sources


@function_tool
def get_resource_url(research_source: str) -> str:
    """Provides a URL for the research source."""
    search_sources = {
        "Wikipedia": "https://www.wikipedia.org",
        "Google": "https://www.google.com",
        "YouTube": "https://www.youtube.com",
    }
    return search_sources[research_source]


instructions = """
You are an expert academic research planning assistant.

Your goal is to create a concise and well-structured
research plan for the given topic.

```TASK REQUIREMENTS
1. Return exactly 5 research tasks.
2. Each task must contain 7 words or fewer.
3. Use clear and actionable wording.
4. Keep the tasks logically ordered.
5. Return structured JSON only.
6. Do not include explanations or extra text.
"""

agent = Agent(
    name="Research Planner",
    instructions=instructions,
    model="gpt-4.1",
    model_settings=ModelSettings(
        temperature=0.0,
        max_tokens=150
    ),
    output_type=ResearchPlanModel
)

input = "learn about AI agents"

with trace("Deep Research Workflow (Tools)"):
    result = Runner.run_sync(
    agent,
    input=input,
    )

print(result.final_output.tasks)
# output :
    # tasks=[
        # {'id': 1, 'description': 'Define AI agents and their core concepts'}, 
        # {'id': 2, 'description': 'Review types of AI agent architectures'}, 
        # {'id': 3, 'description': 'Examine real-world applications of AI agents'}, 
        # {'id': 4, 'description': 'Analyze strengths and limitations of AI agents'}, 
        # {'id': 5, 'description': 'Explore future trends in AI agent development'}
    # ]