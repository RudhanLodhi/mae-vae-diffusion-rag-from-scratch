import torch
from part_c_diffusion.model import Diffusion
from part_c_diffusion.schedule import DiffusionSchedule


@torch.no_grad()
def sample_ddpm(model, schedule, class_labels, device, image_size=28, save_steps=None):
    """sample new images from the trained diffusion model

    Args:
        model (torch.nn.Module): trained diffusion model
        schedule (DiffusionSchedule): diffusion schedule object
        class_labels (torch.Tensor): class labels for conditional generation of shape (batch,)
        device (torch.device or str): device to run the model on
        image_size (int, optional): size of the generated images. Defaults to 28.
        save_steps (list, optional): list of steps at which to save the generated images. Defaults to None.
    
    Returns:
        torch.Tensor: generated images of shape (batch, 1, image_size, image_size)
        list: list of snapshots of the generated images at the specified steps
    """
    model.eval()
    class_labels = class_labels.to(device=device, dtype=torch.long)
    batch_size = class_labels.shape[0]

    x_t = torch.randn(batch_size, 1, image_size, image_size, device=device)  # start from pure noise

    save_set = set(save_steps) if save_steps is not None else set()
    snapshots = []

    for t in reversed(range(schedule.T)):
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
        eps_pred = model(x_t, t_batch, class_labels)

        beta_t = schedule.betas[t]
        sqrt_recip_alpha_t = schedule.sqrt_recip_alphas[t]
        sqrt_one_minus_ab_t = schedule.sqrt_one_minus_alphas_cumprod[t]
        sigma_t = schedule.sigma[t]

        # posterior mean: (1 / sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * eps_pred)
        mean = sqrt_recip_alpha_t * (x_t - beta_t / sqrt_one_minus_ab_t * eps_pred)
        if t > 0:
            noise = torch.randn_like(x_t)
            x_t = mean + sigma_t * noise
        else:
            x_t = mean  # no noise at the last step

        if t in save_set:
            snapshots.append((x_t.clamp(-1.0, 1.0) + 1.0) / 2.0)  # scale to [0, 1]

    images = (x_t.clamp(-1.0, 1.0) + 1.0) / 2.0  # scale to [0, 1]
    
    return images, snapshots
