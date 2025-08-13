from __future__ import annotations
import torch
import torch.nn as nn
class Encoder(nn.Module):
    """
    Convolutional encoder that compresses 64×64 RGB emojis into latent
    mean and log variance vectors.
    """
    def __init__(self, latent_size: int = 128):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),  # (B,64,32,32)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1),  # (B,128,16,16)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1),  # (B,256,8,8)
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Flatten(),
        )
        self.flattened_size = 256 * 8 * 8
        self.fc_mu = nn.Linear(self.flattened_size, latent_size)
        self.fc_logvar = nn.Linear(self.flattened_size, latent_size)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.conv_layers(inputs)
        mean = self.fc_mu(features)
        log_variance = self.fc_logvar(features)
        return mean, log_variance


class Decoder(nn.Module):
    """
    Decoder network that reconstructs 64×64 RGB emojis from latent vectors.
    Outputs values in [-1, 1] range using tanh activation.
    """
    def __init__(self, latent_size: int = 128, dropout_prob: float = 0.2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_size, 256 * 4 * 4),
            nn.Dropout(dropout_prob),
        )
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # (B, 128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # (B, 64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),  # (B, 32, 32, 32)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 3, 4, 2, 1),  # (B, 3, 64, 64)
            nn.Tanh(),
        )

    def forward(self, latent_vec: torch.Tensor) -> torch.Tensor:
        x = self.fc(latent_vec).view(-1, 256, 4, 4)
        reconstruction = self.deconv_layers(x)
        return reconstruction


class VAE(nn.Module):
    """
    β-VAE combining encoder and decoder with reparameterization trick.
    """
    def __init__(self, latent_size: int = 128):
        super().__init__()
        self.encoder = Encoder(latent_size)
        self.decoder = Decoder(latent_size)

    @staticmethod
    def reparameterize(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mean + epsilon * std

    def encode(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(inputs)

    def decode(self, latent_vec: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent_vec)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar = self.encode(inputs)
        latent_sample = self.reparameterize(mean, logvar)
        reconstruction = self.decode(latent_sample)
        return reconstruction, mean, logvar


def initialize_weights(module: nn.Module) -> None:
    """
    Applies Xavier uniform initialization to conv and linear layers for better training.
    """
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
