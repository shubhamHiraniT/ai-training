from pydantic import BaseModel, Field
from typing import Literal, TypedDict, Annotated, Any
import operator



class ModeratorNextAgentSchema(BaseModel):
    next_agent: Literal["pro agent", "con agent", "summariser agent"]
    word_limit: Literal["500","200", "100"] | None
    current_debate_round: Literal["opening", "rebuttal", "closing"] | None = Field(default=None, description="Current debate round among the given value")
    winner: Literal["pro agent", "con agent"] | None = Field(default=None,description="winner of the entire debate. Only provide winner after the three rounds completed otherwise return None")
    winner_reasoning: str | None = Field(default=None, description="50 words Reason on why you have selected particular agent as the winner of the entire debate. Only provide winner reason after the three rounds completed otherwise return None")

class DebateAgentState(TypedDict):
    topic: str
    current_round: Literal["opening", "rebuttal", "closing"] | None = None
    transcript: Annotated[str, operator.add]
    word_limit: int
    retrieved_memory: dict[Any]
    winner: Literal["pro agent", "con agent"] | None  = None
    winner_reason: str | None = None
    


class SubagentArgumentsStructure(BaseModel):
    arguments: str = Field(description="Based on the given role/subagent you need to provide arguments")


class KeyArgumentSchema(BaseModel):
    arguments: list[str]


class SummariserAgentBaseSchema(BaseModel):
    pro: KeyArgumentSchema
    cons: KeyArgumentSchema
