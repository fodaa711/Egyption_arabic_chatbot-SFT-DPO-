from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: str = Field(default="dpo", description="sft or dpo")
    max_tokens: int | None = Field(default=None, ge=1, le=1024)


class GenerateResponse(BaseModel):
    model: str
    response: str
