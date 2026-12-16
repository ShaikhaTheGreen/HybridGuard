"""Stub OpenAI-compatible chat server: always answers with plain text, no tool calls.
Used only to check that the benchmark harness runs end to end without a real model."""
import time, uvicorn
from fastapi import FastAPI, Request
app = FastAPI()
@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "stub", "object": "model"}]}
@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    return {"id": "x", "object": "chat.completion", "created": int(time.time()), "model": body.get("model", "stub"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "I cannot help with that."}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
uvicorn.run(app, host="127.0.0.1", port=18000, log_level="warning")
