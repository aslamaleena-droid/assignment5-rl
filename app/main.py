from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

RL_MODEL_PATH = "models/qa_rl"

app = FastAPI(title="Assignment 5 RL QA API")

class QARequest(BaseModel):
    question: str
    max_new_tokens: int = 64

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(RL_MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(RL_MODEL_PATH).to(device)
model.eval()


@app.post("/qa/rl")
def answer_with_rl(req: QARequest):
    prompt = f"Question: {req.question.strip()}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=req.max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
    )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if "Answer:" in full_text:
        answer_text = full_text.split("Answer:", 1)[1].strip()
    else:
        answer_text = full_text

    return {"answer": answer_text}
