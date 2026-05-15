from agents import Agent, Runner, ModelSettings
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Agent Instructions
instructions = """
You are a research planning assistant.

**TASK INSTRUCTIONS**
- You will be given a research topic.
- Your task is to provide a plan on how to research this topic.
- Output 5 concise tasks (5 words or less) to your plan.
"""

agent = Agent(
    name="Research Planner",
    instructions=instructions,
    model="gpt-4.1",
    model_settings=ModelSettings(temperature=1.0, max_tokens=150)
)

input = "learn about AI agents"

result = Runner.run_sync(
    agent,
    input=input,
)

print(result.final_output)
# output 1:
    # 1. Review foundational AI agent literature  
    # 2. Explore recent AI agent advancements  
    # 3. Analyze agent architectures and frameworks  
    # 4. Study real-world agent applications  
    # 5. Compare agent types and capabilities
# output 2:
    # 1. Review foundational AI agent literature  
    # 2. Explore current AI agent frameworks  
    # 3. Analyze real-world agent applications  
    # 4. Compare agent architectures and types  
    # 5. Summarize ethical and future trends
# output 3:
    # after changing the heat
    # 1. Define AI agents terminology  
    # 2. Review foundational scholarly articles  
    # 3. Analyze current AI agent frameworks  
    # 4. Compare real-world application cases  
    # 5. Identify key challenges & trends

# Observation:
# Output 1 and Output 2 were generated using the same temperature setting.
# Even with the same settings, some variation still appeared in the responses.
#
# Lines changed between Output 1 and  2:
# - Line 2 changed from:
#   "Explore recent AI agent advancements"
#   to:
#   "Explore current AI agent frameworks"
#
# - Line 3 changed from:
#   "Analyze agent architectures and frameworks"
#   to:
#   "Analyze real-world agent applications"
#
# - Line 4 changed from:
#   "Study real-world agent applications"
#   to:
#   "Compare agent architectures and types"
#
# - Line 5 changed from:
#   "Compare agent types and capabilities"
#   to:
#   "Summarize ethical and future trends"
#
# Line 1 remained identical in both runs.
#
# Output 3 was generated after increasing the temperature to 1.0.
# The response became noticeably more diverse and used different wording,
# showing that higher temperature increases creativity and variability.

