from typing import TypedDict
from pydantic import BaseModel,ConfigDict
from agents import Agent, Runner, ModelSettings
from dotenv import load_dotenv

load_dotenv()


class Task(TypedDict):
    id: int
    description: str


class ResearchPlanModel(BaseModel):
    tasks: list[Task]
    model_config=ConfigDict(
        extra="forbid")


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

user_input = "learn about AI agents"

result = Runner.run_sync(
    agent,
    input=user_input,
)

print(result.final_output)
# output 1 :
    # tasks=[
        # {'id': 1, 'description': 'Define AI agents and their core concepts'}, 
        # {'id': 2, 'description': 'Review types of AI agent architectures'}, 
        # {'id': 3, 'description': 'Examine real-world applications of AI agents'}, 
        # {'id': 4, 'description': 'Analyze strengths and limitations of AI agents'}, 
        # {'id': 5, 'description': 'Explore future trends in AI agent development'}
    # ]
# output 2 is the same as output 1.