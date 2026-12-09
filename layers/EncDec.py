"""Shared self-attention denoiser and Gaussian forward diffusion."""
import torch
import torch.nn as nn


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self, d_model: int, num_heads: int, feedforward_dim: int, dropout: float
    ):
        super(TransformerEncoderBlock, self).__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )


        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, key_padding_mask=None):
        attn_output, _ = self.attention(
            x, x, x, attn_mask=mask, key_padding_mask=key_padding_mask
        )


        x = self.norm1(x + self.dropout(attn_output))

        ff_output = self.ff(x)
        output = self.norm2(x + self.dropout(ff_output))
        return output


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        feedforward_dim: int,
        dropout: float,
    ):
        super(TransformerEncoder, self).__init__()

        self.layers = nn.ModuleList(
            [
                TransformerEncoderBlock(d_model, num_heads, feedforward_dim, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, is_mask=True, key_padding_mask=None):
        seq_len = x.size(1)
        mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).triu(1) if is_mask else None
        for layer in self.layers:
            x = layer(x, mask, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        return x


class Diffusion(nn.Module):
    def __init__(
        self,
        time_steps: int,
        device: torch.device,
        scheduler: str = "cosine",
    ):
        super(Diffusion, self).__init__()
        self.device = device
        self.time_steps = time_steps

        if scheduler == "cosine":
            self.register_buffer("betas", self._cosine_beta_schedule().to(self.device))

        elif scheduler == "linear":
            self.register_buffer("betas", self._linear_beta_schedule().to(self.device))
        else:
            raise ValueError(f"Invalid scheduler: {scheduler}")

        self.register_buffer("alpha", 1 - self.betas)
        self.register_buffer("gamma", torch.cumprod(self.alpha, dim=0))


    def _cosine_beta_schedule(self, s=0.008):
        steps = self.time_steps + 1
        x = torch.linspace(0, self.time_steps, steps)
        alphas_cumprod = (
            torch.cos(((x / self.time_steps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        )
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)

    def _linear_beta_schedule(self, beta_start=1e-4, beta_end=0.02):
        betas = torch.linspace(beta_start, beta_end, self.time_steps)
        return betas

    def sample_time_steps(self, shape):


        return torch.randint(0, self.time_steps, shape, device=self.gamma.device)

    def noise(self, x, t):

        noise = torch.randn_like(x)
        gamma_t = self.gamma[t]
        while gamma_t.dim() < x.dim():
            gamma_t = gamma_t.unsqueeze(-1)
        noisy_x = torch.sqrt(gamma_t) * x + torch.sqrt(1 - gamma_t) * noise
        return noisy_x, noise

    def forward(self, x):
        t = self.sample_time_steps((x.shape[0],))

        noisy_x, noise = self.noise(x, t)

        return noisy_x, noise, t
