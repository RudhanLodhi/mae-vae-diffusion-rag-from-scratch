"""MiniLM bi-encoder wrapper using Hugging Face transformers with mean pooling and L2 norm."""

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

RETRIEVER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def mean_pool(last_hidden_state, attention_mask):
    """Average token embeddings over non-padding tokens using the attention mask.

    Args:
        last_hidden_state (torch.Tensor): Model hidden states of shape (B, T, D).
        attention_mask (torch.Tensor): Binary mask of shape (B, T) with 1 for real tokens.

    Returns:
        torch.Tensor: Mean-pooled embeddings of shape (B, D).
    """
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class MiniLMEmbedder:
    """Encodes text chunks and questions into 384-D L2-normalised vectors using MiniLM."""

    def __init__(self, model_name=RETRIEVER_MODEL, device=None):
        """Load the pretrained tokenizer and transformer encoder via `transformers`.

        Args:
            model_name (str): Hugging Face model ID for the bi-encoder.
            device (torch.device or str, optional): Target device; defaults to CUDA if available.
        """
        self.model_name = model_name
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts, batch_size=256, max_length=256):
        """Encode a list of strings into L2-normalised float32 embeddings.

        Args:
            texts (list of str): Input texts to embed.
            batch_size (int): Number of texts encoded per forward pass.
            max_length (int): Maximum token length before truncation.

        Returns:
            np.ndarray: Float32 embedding matrix of shape (len(texts), 384) with unit L2 norm.
        """
        if isinstance(texts, str):
            texts = [texts]

        all_embs = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**encoded)
            pooled = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            normed = F.normalize(pooled, p=2, dim=1)
            all_embs.append(normed.cpu().numpy().astype(np.float32))

        return np.vstack(all_embs)
