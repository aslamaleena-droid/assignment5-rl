import torch
import torch.nn.functional as F
from torch.optim import Adam
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_MODEL_PATH = "models/qa_base"
RL_MODEL_PATH = "models/qa_rl"

# Make this run FAST
MAX_NEW_TOKENS = 16
LR = 1e-6
EPOCHS = 1


def compute_reward(answer_text: str) -> float:
    """
    Reward answers that follow this format:

    [Reasoning]
    <one or more sentences>

    [Answer]
    <short final answer>
    """
    text = answer_text.strip()
    reward = 0.0

    has_reasoning = "[Reasoning]" in text
    has_answer = "[Answer]" in text

    if has_reasoning:
        reward += 1.0
    if has_answer:
        reward += 1.0

    if has_reasoning and has_answer:
        if text.index("[Reasoning]") < text.index("[Answer]"):
            reward += 0.5

    # small penalty for super short answers
    if len(text.split()) < 8:
        reward -= 0.3

    return reward


def sample_answer_with_logprobs(model, tokenizer, question: str, device):
    model.eval()
    prompt = f"Question: {question.strip()}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    generated_ids = inputs["input_ids"]
    logprobs = []

    for _ in range(MAX_NEW_TOKENS):
        outputs = model(generated_ids)
        logits = outputs.logits[:, -1, :]
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        next_token = torch.multinomial(probs, num_samples=1)
        next_logprob = log_probs.gather(1, next_token)

        generated_ids = torch.cat([generated_ids, next_token], dim=-1)
        logprobs.append(next_logprob.squeeze(0))

    full_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    if "Answer:" in full_text:
        answer_text = full_text.split("Answer:", 1)[1].strip()
    else:
        answer_text = full_text

    return answer_text, torch.cat(logprobs, dim=0)


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    optimizer = Adam(model.parameters(), lr=LR)

    questions = [
        "What is the capital of France?",
        "Who wrote The Count of Monte Cristo?",
        "What is 2 + 2?",
        "What is the capital of Spain?",
        "What is the capital of Italy?",
    ]

    for epoch in range(EPOCHS):
        for q in questions:
            model.train()
            optimizer.zero_grad()

            answer_text, logprobs = sample_answer_with_logprobs(
                model, tokenizer, q, device
            )
            reward = compute_reward(answer_text)

            loss = -reward * logprobs.sum()

            loss.backward()
            optimizer.step()

            print(f"Epoch {epoch} | Q: {q}")
            print(f"Answer:\n{answer_text}")
            print(f"Reward: {reward:.3f} | Loss: {loss.item():.4f}")
            print("-" * 50)

    model.save_pretrained(RL_MODEL_PATH)
    tokenizer.save_pretrained(RL_MODEL_PATH)
    print(f"Saved RL-tuned model to {RL_MODEL_PATH}")


if __name__ == "__main__":
    main()

