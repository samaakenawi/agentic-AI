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
You are a research planning assistant.

**TASK INSTRUCTIONS**
- You will be given a research topic.
- Your task is to provide a plan on how to research this topic.
- Output exactly 5 tasks.
- Each task description must be 5 words or less.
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
# output :
    # tasks=[
        #{'id': 1, 'description': 'Review AI agent definitions'}, 
        # {'id': 2, 'description': 'Study agent architectures overview'}, 
        # {'id': 3, 'description': 'Explore real-world agent applications'}, 
        # {'id': 4, 'description': 'Compare agent types and uses'}, 
        # {'id': 5, 'description': 'Summarize key AI agent concepts'}
    # ]