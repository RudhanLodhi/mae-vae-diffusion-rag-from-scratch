import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    
    def __init__(self, latent_dim = 16):
        """initializer of VAE model

        Args:
            latent_dim (int, optional): dimension of latent space. Defaults to 16.
        """
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=32, out_channels=1, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, x):
        """encode the input image to the latent space

        Args:
            x (torch.Tensor): input image tensor of shape (batch_size, 1, 28, 28)


        Returns:
            tuple: a tuple of (mu, logvar) where both are tensors of shape (batch_size, latent_dim)
        """
        x = self.encoder(x)  # (batch_size, 1, 28, 28) -> (batch_size, 32, 14, 14) -> (batch_size, 64, 7, 7)
        x = x.view(x.size(0), -1)  # (batch_size, 64 * 7 * 7)
        mu = self.fc_mu(x)  # (batch_size, latent_dim)
        logvar = self.fc_logvar(x)  # (batch_size, latent_dim)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """reparameterization trick to sample from N(mu, var) from N(0,1)

        Args:
            mu (torch.Tensor): mean tensor of shape (batch_size, latent_dim)
            logvar (torch.Tensor): log variance tensor of shape (batch_size, latent_dim)

        Returns:
            torch.Tensor: sampled latent vector of shape (batch_size, latent_dim)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std  # (batch_size, latent_dim)
        return z
    
    def decode(self, z):
        """decode the latent vector to the reconstructed image

        Args:
            z (torch.Tensor): latent vector of shape (batch_size, latent_dim)

        Returns:
            torch.Tensor: reconstructed image of shape (batch_size, 1, 28, 28)
        """
        z = self.fc_dec(z)  # (batch_size, 64 * 7 * 7)
        z = z.view(z.size(0), 64, 7, 7)  # (batch_size, 64, 7, 7)
        x_recon = self.decoder(z)  # (batch_size, 64, 7, 7) -> (batch_size, 32, 14, 14)-> (batch_size, 1, 28, 28)
        return x_recon

    def forward(self, x):
        """forward pass of VAE model

        Args:
            x (torch.Tensor): input image tensor of shape (batch_size, 1, 28, 28)

        Returns:
            tuple: a tuple of (x_recon, mu, logvar) where x_recon is the reconstructed image tensor of shape (batch_size, 1, 28, 28), mu and logvar are tensors of shape (batch_size, latent_dim)
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar


def vae_loss(x, x_recon, mu, logvar):
    """vae loss function
    minimizes (reconstruction loss BCE + KL divergence)

    Args:
        x (torch.Tensor): input image tensor of shape (batch_size, 1, 28, 28)
        x_recon (torch.Tensor): reconstructed image tensor of shape (batch_size, 1, 28, 28)
        mu (torch.Tensor): mean tensor of shape (batch_size, latent_dim)
        logvar (torch.Tensor): log variance tensor of shape (batch_size, latent_dim)

    Returns:
        tuple: a tuple of (loss, recon_loss, kl_div) where loss is the total loss, recon_loss is the reconstruction loss, and kl_div is the KL divergence
    """
    recon_loss = F.binary_cross_entropy_with_logits(x_recon, x, reduction='none').sum(dim=(1, 2, 3)).mean()
    kl_div = 0.5 * torch.sum(mu**2 + torch.exp(logvar) - logvar - 1, dim=1).mean()
    return recon_loss + kl_div, recon_loss, kl_div
