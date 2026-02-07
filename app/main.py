from fastapi import FastAPI, HTTPException
from app.schemas import GenerateRequest, GenerateResponse
from app.model import LLMEngine


app = FastAPI(title="Egyptian Arabic LLM API (SFT vs DPO)", version="1.0.0")

engine = LLMEngine("configs/config.yaml")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if req.model.lower() not in ("sft", "dpo"):
        raise HTTPException(status_code=400, detail="model must be 'sft' or 'dpo'")

    try:
        text = engine.generate(req.prompt, req.model, req.max_tokens)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return GenerateResponse(model=req.model.lower(), response=text)
