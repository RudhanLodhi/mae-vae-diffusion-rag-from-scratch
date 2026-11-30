import torch


@torch.no_grad()
def reconstruct(model, x):
    """reconstruct the input image using the trained VAE model

    Args:
        model (torch.nn.Module): trained VAE model
        x (torch.Tensor): input image tensor of shape (batch_size, 1, 28, 28)

    Returns:
        torch.Tensor: reconstructed image tensor in [0, 1] of shape (batch_size, 1, 28, 28)
    """
    model.eval()
    logits, _, _ = model(x)
    return torch.sigmoid(logits)


@torch.no_grad()
def sample_prior(model, n=64, device="cpu"):
    """sample new images from the trained VAE model's N(0, I) prior

    Args:
        model (torch.nn.Module): trained VAE model
        n (int): number of samples to generate
        device (torch.device or str): device to run the model on

    Returns:
        torch.Tensor: generated images tensor in [0, 1] of shape (n, 1, 28, 28)
    """
    model.eval()
    z = torch.randn(n, model.latent_dim, device=device)
    samples = torch.sigmoid(model.decode(z))
    return samples


@torch.no_grad()
def interpolate(model, x1, x2, steps=10):
    """interpolate between two images in the latent space using the trained VAE model

    Args:
        model (torch.nn.Module): trained VAE model
        x1 (torch.Tensor): first input image tensor of shape (1, 28, 28) or (1, 1, 28, 28)
        x2 (torch.Tensor): second input image tensor of shape (1, 28, 28) or (1, 1, 28, 28)
        steps (int): number of interpolation steps

    Returns:
        torch.Tensor: interpolated images tensor in [0, 1] of shape (steps, 1, 28, 28)
    """
    model.eval()
    if x1.ndim == 3:
        x1 = x1.unsqueeze(0)
    if x2.ndim == 3:
        x2 = x2.unsqueeze(0)

    mu1, _ = model.encode(x1)
    mu2, _ = model.encode(x2)

    interpolated_images = []
    for alpha in torch.linspace(0, 1, steps, device=mu1.device):
        z_interp = (1 - alpha) * mu1 + alpha * mu2
        x_interp = torch.sigmoid(model.decode(z_interp))
        interpolated_images.append(x_interp)

    return torch.cat(interpolated_images, dim=0)
