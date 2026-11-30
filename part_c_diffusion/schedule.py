import torch
import torch.nn as nn


class DiffusionSchedule(nn.Module):

    def __init__(self, T = 1000, beta_start = 1e-4, beta_end = 0.02):
        """initializer of DiffusionSchedule

        Args:
            T (int, optional): number of diffusion steps. Defaults to 1000.
            beta_start (float, optional): starting value of beta. Defaults to 1e-4.
            beta_end (float, optional): ending value of beta. Defaults to 0.02.
        """
        super().__init__()
        self.T = T

        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("sigma", torch.sqrt(betas))  # sigma_t^2 = beta_t

    def q_sample(self, x_0, t, noise = None):
        """closed-form forward process: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps

        Args:
            x_0 (torch.Tensor): clean images in [-1, 1] of shape (batch, 1, 28, 28)
            t (torch.Tensor): Integer timesteps of shape (batch,) in [0, T - 1]
            noise (torch.Tensor, optional): optional Gaussian noise N(0, I) of same shape as x_0. Defaults to None, in which case noise is sampled from N(0, I).

        Returns:
            torch.Tensor: noisy images x_t of shape (batch, 1, 28, 28)
            torch.Tensor: the noise used to generate x_t
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_ab = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_ab = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        x_t = sqrt_ab * x_0 + sqrt_one_minus_ab * noise
        return x_t, noise
