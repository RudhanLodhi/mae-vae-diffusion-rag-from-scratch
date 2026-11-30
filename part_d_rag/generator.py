"""Prompt construction and greedy generation with Qwen2.5-1.5B-Instruct (Part D.5)."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GENERATOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MEDICAL_NOTICE = "For educational use only. Not medical advice."


def build_messages(question, top_chunks):
    """Build chat messages instructing the model to answer only from numbered passages [1]-[5].

    Args:
        question (str): Biomedical research question.
        top_chunks (list of dict): Top retrieved chunks (each containing `text`).

    Returns:
        list of dict: Chat messages formatted for `tokenizer.apply_chat_template`.
    """
    passages_block = "\n\n".join(
        f"[{i}] {chunk['text']}" for i, chunk in enumerate(top_chunks, start=1)
    )
    system_prompt = (
        "You are a biomedical research assistant. Answer the question using ONLY the provided passages. "
        "Cite the supporting passage numbers in square brackets like [1] or [2]. "
        "If the passages do not contain the answer, say exactly: "
        "\"I do not know based on the provided passages.\""
    )
    user_prompt = f"Passages:\n{passages_block}\n\nQuestion: {question}\n\nAnswer:"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class RAGGenerator:
    """Wrapper around Qwen/Qwen2.5-1.5B-Instruct for grounded biomedical QA."""

    def __init__(self, model_name=GENERATOR_MODEL, device=None):
        """Load tokenizer and causal LM (float16 on CUDA, float32 on CPU).

        Args:
            model_name (str): Hugging Face model ID for the generator.
            device (torch.device or str, optional): Target device; defaults to CUDA if available.
        """
        self.model_name = model_name
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, question, top_chunks, max_new_tokens=256):
        """Generate a cited answer from the top retrieved chunks using greedy decoding.

        Args:
            question (str): Biomedical question string.
            top_chunks (list of dict): Top-5 retrieved chunk records.
            max_new_tokens (int): Maximum number of new tokens to generate (default 256).

        Returns:
            str: Generated answer text.
        """
        messages = build_messages(question, top_chunks)
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = output_ids[0, input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
