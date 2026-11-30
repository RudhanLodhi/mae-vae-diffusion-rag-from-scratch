"""Masked Autoencoder (MAE) model and masked-patch MSE loss for EuroSAT RGB tiles."""

import torch
import torch.nn as nn

from utils.eurosat import PATCH, patchify, unpatchify


class MAE(nn.Module):
    """Asymmetric Vision Transformer Masked Autoencoder for 64x64 RGB images.

    Cuts each image into 64 patches (8x8x3 = 192 dims), masks 75% (48 patches)
    per image, encodes only the 16 visible patches, and decodes all 64 positions
    with a lightweight Transformer decoder to predict masked patch pixels.
    """

    def __init__(
        self,
        num_patches=64,
        patch_dim=192,
        enc_dim=192,
        enc_layers=6,
        enc_heads=3,
        enc_ff=768,
        dec_dim=128,
        dec_layers=2,
        dec_heads=4,
        dec_ff=512,
        mask_ratio=0.75,
        patch_size=PATCH,
    ):
        """Initialize the MAE encoder, decoder, and learned embeddings.

        Args:
            num_patches (int): Number of non-overlapping patches per image.
            patch_dim (int): Flattened pixel dimension of one patch (8*8*3 = 192).
            enc_dim (int): Encoder embedding width.
            enc_layers (int): Number of Transformer layers in the encoder.
            enc_heads (int): Number of attention heads in the encoder.
            enc_ff (int): Feed-forward hidden dimension in the encoder.
            dec_dim (int): Decoder embedding width.
            dec_layers (int): Number of Transformer layers in the decoder.
            dec_heads (int): Number of attention heads in the decoder.
            dec_ff (int): Feed-forward hidden dimension in the decoder.
            mask_ratio (float): Fraction of patches masked per image (0.75).
            patch_size (int): Spatial size of each square patch.
        """
        super().__init__()
        self.num_patches = num_patches
        self.patch_dim = patch_dim
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size

        # Encoder components
        self.patch_embed = nn.Linear(patch_dim, enc_dim)
        self.enc_pos_embed = nn.Parameter(torch.randn(1, num_patches, enc_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=enc_dim,
            nhead=enc_heads,
            dim_feedforward=enc_ff,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(enc_dim)

        # Decoder components
        self.dec_embed = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dec_dim) * 0.02)
        self.dec_pos_embed = nn.Parameter(torch.randn(1, num_patches, dec_dim) * 0.02)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=dec_dim,
            nhead=dec_heads,
            dim_feedforward=dec_ff,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=dec_layers, enable_nested_tensor=False)
        self.dec_head = nn.Linear(dec_dim, patch_dim)

    def random_masking(self, x, mask_ratio=None):
        """Randomly keep (1 - mask_ratio) patches independently per image.

        Args:
            x (torch.Tensor): Embedded patches of shape (N, L, D).
            mask_ratio (float, optional): Override default masking ratio.

        Returns:
            tuple: (x_visible, mask, ids_restore) where x_visible has shape
                (N, len_keep, D), mask has shape (N, L) with 1 for masked and
                0 for visible, and ids_restore has shape (N, L).
        """
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        N, L, D = x.shape
        len_keep = int(round(L * (1.0 - ratio)))

        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_visible = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

        mask = torch.ones(N, L, device=x.device)
        mask[:, :len_keep] = 0.0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_visible, mask, ids_restore

    def encode_visible(self, patches, mask_ratio=None):
        """Embed patches, mask 75%, and encode only the visible patches.

        Args:
            patches (torch.Tensor): Patch tensor of shape (N, 64, 192).
            mask_ratio (float, optional): Override default masking ratio.

        Returns:
            tuple: (latent, mask, ids_restore).
        """
        x = self.patch_embed(patches) + self.enc_pos_embed
        x_vis, mask, ids_restore = self.random_masking(x, mask_ratio=mask_ratio)
        latent = self.enc_norm(self.encoder(x_vis))
        return latent, mask, ids_restore

    def encode_all(self, images):
        """Encode all 64 patches without masking and mean-pool into one feature vector.

        Args:
            images (torch.Tensor): RGB images of shape (N, 3, 64, 64).

        Returns:
            torch.Tensor: Pooled image features of shape (N, 192).
        """
        patches = patchify(images, p=self.patch_size)
        x = self.patch_embed(patches) + self.enc_pos_embed
        encoded = self.enc_norm(self.encoder(x))
        return encoded.mean(dim=1)

    def decode(self, latent, ids_restore):
        """Reconstruct all 64 patches from encoded visible tokens and mask tokens.

        Args:
            latent (torch.Tensor): Encoded visible tokens of shape (N, 16, 192).
            ids_restore (torch.Tensor): Unshuffling indices of shape (N, 64).

        Returns:
            torch.Tensor: Predicted patch pixels of shape (N, 64, 192).
        """
        x = self.dec_embed(latent)
        num_mask = ids_restore.shape[1] - x.shape[1]
        mask_tokens = self.mask_token.expand(x.shape[0], num_mask, -1)

        # Concatenate visible + mask tokens and restore original patch order
        x_full = torch.cat([x, mask_tokens], dim=1)
        x_full = torch.gather(x_full, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, self.dec_dim))
        x_full = x_full + self.dec_pos_embed
        return self.dec_head(self.decoder(x_full))

    def forward(self, images, mask_ratio=None):
        """Run one masked autoencoding forward pass.

        Args:
            images (torch.Tensor): RGB images of shape (N, 3, 64, 64).
            mask_ratio (float, optional): Override default masking ratio.

        Returns:
            tuple: (pred, target, mask) with pred/target of shape (N, 64, 192)
                and mask of shape (N, 64).
        """
        target = patchify(images, p=self.patch_size)
        latent, mask, ids_restore = self.encode_visible(target, mask_ratio=mask_ratio)
        pred = self.decode(latent, ids_restore)
        return pred, target, mask

    @torch.no_grad()
    def reconstruct(self, images, mask_ratio=None, mask_fill=0.5):
        """Generate masked inputs and reconstructions with predicted masked patches pasted in.

        Args:
            images (torch.Tensor): RGB images of shape (N, 3, 64, 64) in [0, 1].
            mask_ratio (float, optional): Override default masking ratio.
            mask_fill (float): Grey value used to visualize masked patches.

        Returns:
            tuple: (masked_imgs, recon_imgs, mask) where image tensors have shape (N, 3, 64, 64).
        """
        pred, target, mask = self.forward(images, mask_ratio=mask_ratio)
        m = mask.unsqueeze(-1)
        masked_patches = target * (1.0 - m) + mask_fill * m
        recon_patches = target * (1.0 - m) + pred.clamp(0.0, 1.0) * m
        return (
            unpatchify(masked_patches, p=self.patch_size),
            unpatchify(recon_patches, p=self.patch_size),
            mask,
        )


def mae_loss(pred, target, mask):
    """Compute mean squared error over masked patches only.

    Args:
        pred (torch.Tensor): Predicted patches of shape (N, L, patch_dim).
        target (torch.Tensor): Ground-truth patches of shape (N, L, patch_dim).
        mask (torch.Tensor): Binary mask of shape (N, L) with 1 on masked patches.

    Returns:
        torch.Tensor: Scalar MSE loss averaged over masked patches.
    """
    per_patch_mse = ((pred - target) ** 2).mean(dim=-1)
    return (per_patch_mse * mask).sum() / mask.sum().clamp(min=1.0)
