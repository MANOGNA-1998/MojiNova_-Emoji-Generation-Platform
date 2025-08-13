import argparse
import pathlib
from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torchvision.transforms as T
from emoji_vae import VAE, initialize_weights
from emoji_dataset import EmojiDataset
def compute_vae_loss(
    reconstructed: torch.Tensor,
    original: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta_factor: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the total VAE loss = reconstruction + beta * KL divergence.
    """
    reconstruction_loss = F.mse_loss(reconstructed, original, reduction='mean')
    kl_divergence = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    total_loss = reconstruction_loss + beta_factor * kl_divergence
    return total_loss, reconstruction_loss, kl_divergence


def latent_interpolate(
    vae_model: VAE,
    start_img: torch.Tensor,
    end_img: torch.Tensor,
    num_steps: int = 8,
    device: str = "cpu"
) -> torch.Tensor:
    """
    Linearly interpolate in latent space between two emoji images.
    """
    vae_model.eval()
    with torch.no_grad():
        mu_start, _ = vae_model.encode(start_img.unsqueeze(0).to(device))
        mu_end, _ = vae_model.encode(end_img.unsqueeze(0).to(device))
        alphas = np.linspace(0, 1, num_steps)
        interpolated_latents = [mu_start[0] * (1 - alpha) + mu_end[0] * alpha for alpha in alphas]
        interpolated_imgs = torch.cat([vae_model.decode(lat.unsqueeze(0)).cpu() for lat in interpolated_latents], dim=0)
    return interpolated_imgs


def train_vae(cfg: argparse.Namespace) -> None:
    """
    Train the VAE model on the emoji dataset.
    """
    transforms = T.Compose([
        T.Resize((64, 64)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    dataset = EmojiDataset(
        images_folder=cfg.data_dir,
        grayscale=False,
        max_samples=cfg.sample_size,
        transform=transforms,
    )
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    vae_model = VAE(cfg.latent_size).to(device)
    vae_model.apply(initialize_weights)
    optimizer = torch.optim.Adam(vae_model.parameters(), lr=cfg.learning_rate)
    output_dir = pathlib.Path("outputs")
    output_dir.mkdir(exist_ok=True)
    for epoch in range(1, cfg.epochs + 1):
        vae_model.train()
        total_loss = 0.0
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        for batch_idx, images in enumerate(dataloader, start=1):
            images = images.to(device)
            optimizer.zero_grad()
            reconstructed_imgs, mu, log_var = vae_model(images)
            loss, recon_loss, kl_loss = compute_vae_loss(reconstructed_imgs, images, mu, log_var, cfg.beta)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            print(f"Epoch {epoch:3d} | Batch {batch_idx:4d} | "
                  f"Total Loss {loss.item():.4f} | Recon Loss {recon_loss.item():.4f} | KL Loss {kl_loss.item():.4f}")
        num_batches = len(dataloader)
        print(f"[Epoch {epoch:3d} Summary] Avg Total Loss: {total_loss/num_batches:.4f}, "
              f"Avg Recon Loss: {total_recon_loss/num_batches:.4f}, Avg KL Loss: {total_kl_loss/num_batches:.4f}")
        if epoch % cfg.save_every == 0:
            vae_model.eval()
            with torch.no_grad():
                rand_latents = torch.randn(64, cfg.latent_size, device=device)
                samples = vae_model.decode(rand_latents).cpu()
                vutils.save_image(samples, output_dir / f"random_samples_epoch{epoch:03d}.png", nrow=8, normalize=True, scale_each=True)
                recon_grid = torch.cat([images[:8].cpu(), reconstructed_imgs[:8].cpu()])
                vutils.save_image(recon_grid, output_dir / f"reconstructions_epoch{epoch:03d}.png", nrow=8, normalize=True, scale_each=True)
                interpolation_imgs = latent_interpolate(vae_model, dataset[0], dataset[1], num_steps=8, device=device)
                vutils.save_image(interpolation_imgs, output_dir / f"interpolation_epoch{epoch:03d}.png", nrow=8, normalize=True, scale_each=True)
    torch.save(vae_model.state_dict(), cfg.vae_weights_path)
    print(f"Training complete. Model weights saved to '{cfg.vae_weights_path}'.")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VAE on 64x64 emoji dataset")
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--vae_weights_path", default="vae_final_weights.pt")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--latent_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--sample_size", type=int, default=300)
    args = parser.parse_args()
    train_vae(args)
