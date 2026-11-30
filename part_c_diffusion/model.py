import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DModel


class Diffusion(nn.Module):

    def __init__(self, num_classes = 40):
        """initializer of Diffusion model

        Args:
            num_classes (int, optional): number of classes for class-conditional generation. Defaults to 40.
        """
        super().__init__()
        self.unet = UNet2DModel(
            sample_size=28,  # the target image resolution
            in_channels=1,  # the number of input channels, 1 for grayscale images
            out_channels=1,  # the number of output channels
            layers_per_block=2,  # how many ResNet layers to use per UNet block
            block_out_channels=(32, 64, 128),  # more channels -> more parameters
            down_block_types=(
                "DownBlock2D",  # a regular ResNet downsampling block
                "AttnDownBlock2D",  # a ResNet downsampling block with attention
                "AttnDownBlock2D",  
            ),
            up_block_types=(
                "AttnUpBlock2D",  # a ResNet upsampling block with attention
                "AttnUpBlock2D",
                "UpBlock2D",  # a regular ResNet upsampling block
            ),
            num_class_embeds=num_classes,  # number of classes for class-conditional generation
        )

    def forward(self, x, t, y):
        """forward pass of the diffusion model

        Args:
            x (torch.Tensor): input image tensor of shape (batch_size, 1, 28, 28)
            t (torch.Tensor): time step tensor of shape (batch_size,)
            y (torch.Tensor): class label tensor of shape (batch_size,)

        Returns:
            torch.Tensor: output image tensor of shape (batch_size, 1, 28, 28)
        """
        return self.unet(x, t, y).sample


def diffusion_loss(eps_pred, eps):
    """compute the diffusion loss for a batch of images

    Args:
        eps_pred (torch.Tensor): predicted noise tensor of shape (batch_size, 1, 28, 28)
        eps (torch.Tensor): true noise tensor of shape (batch_size, 1, 28, 28)

    Returns:
        torch.Tensor: the diffusion loss (mean squared error between predicted and true noise)
    """
    return F.mse_loss(eps_pred, eps)
