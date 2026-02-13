#!/usr/bin/env python
"""
Multimodal TERS Training Script

Train a Multimodal Attention U-Net for molecular structure prediction from TERS data.
Combines spectral images with frequency peaks using various fusion strategies.

Usage:
    python train_multimodal.py --fusion_type late --epochs 50 --lr 1e-4
    python train_multimodal.py --fusion_type none  # Image-only baseline
    python train_multimodal.py --compare  # Compare all fusion strategies
"""

import os
import wandb
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import h5py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# Add project to path
sys.path.append('/scratch/work/sethih1/Multimodal_TERS')

from src.models.layers import ResBlock, AttentionBlock2d
from src.transforms import NormalizeVectorized, MinimumToZeroVectorized
from src.losses import get_loss_function


# =============================================================================
# Dataset
# =============================================================================

class MultimodalTERSDataset(Dataset):
    """
    Multimodal TERS Dataset that returns:
    - image: spectral channels (C, H, W)
    - frequencies: padded frequency vector (max_freqs,)
    - freq_mask: mask indicating valid frequencies (max_freqs,)
    - target: segmentation target (4, H, W)
    """
    
    def __init__(self, hdf5_path, num_channels=400, max_freqs=60, t_image=None, train_aug=False):
        super().__init__()
        self.hdf5_path = hdf5_path
        self.num_channels = num_channels
        self.max_freqs = max_freqs
        self.t_image = t_image
        self.train_aug = train_aug
        
        self.hf = h5py.File(hdf5_path, 'r')
        
        channels_key = f'channels_{num_channels}'
        self.channels = self.hf[channels_key]
        self.targets = self.hf['targets']
        self.length = self.channels.shape[0]
        self.indices = list(self.hf['frequencies'].keys())
        
        print(f"Loaded {self.length} samples from {hdf5_path}")
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        image = self.channels[idx]
        image = np.transpose(image, (2, 0, 1))
        image = torch.from_numpy(image).float()
        
        target = self.targets[idx]
        target = torch.from_numpy(target).float()
        
        str_idx = self.indices[idx]
        frequencies = np.array(self.hf['frequencies'][str_idx])
        frequencies_norm = frequencies / 4000.0
        
        freq_padded = np.zeros(self.max_freqs, dtype=np.float32)
        freq_mask = np.zeros(self.max_freqs, dtype=np.float32)
        
        n_freqs = min(len(frequencies), self.max_freqs)
        freq_padded[:n_freqs] = frequencies_norm[:n_freqs]
        freq_mask[:n_freqs] = 1.0
        
        freq_padded = torch.from_numpy(freq_padded)
        freq_mask = torch.from_numpy(freq_mask)
        
        if self.t_image is not None:
            image = self.t_image(image)
        
        return {
            'image': image,
            'frequencies': freq_padded,
            'freq_mask': freq_mask,
            'target': target,
            'n_freqs': n_freqs
        }
    
    def close(self):
        self.hf.close()


# =============================================================================
# Frequency Encoder
# =============================================================================

class FrequencyEncoder(nn.Module):
    """Encodes frequency peaks into a feature vector."""
    
    def __init__(self, max_freqs=60, embed_dim=128, hidden_dim=256, output_dim=512):
        super().__init__()
        self.max_freqs = max_freqs
        self.embed_dim = embed_dim
        
        self.freq_embed = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
        
        self.conv1d = nn.Sequential(
            nn.Conv1d(embed_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
    def forward(self, frequencies, freq_mask):
        B = frequencies.shape[0]
        
        freq_expanded = frequencies.unsqueeze(-1)
        freq_embed = self.freq_embed(freq_expanded)
        
        attn_mask = (freq_mask == 0)

        # === FIX: handle all-masked frequency rows to avoid NaN from MultiheadAttention ===
        # If a sample has zero valid frequency peaks (freq_mask all zeros), passing
        # a fully-True `key_padding_mask` to nn.MultiheadAttention can produce
        # all -inf logits -> softmax -> NaN. We avoid that by not passing the
        # key_padding_mask when any sample in the batch has zero valid freqs,
        # then zero-out padded positions afterwards.
        valid_counts = freq_mask.sum(dim=1)  # (B,)
        if (valid_counts == 0).any():
            # run attention without key_padding_mask (safe) and mask outputs
            freq_attn, _ = self.self_attn(freq_embed, freq_embed, freq_embed, key_padding_mask=None)
            freq_attn = freq_attn * freq_mask.unsqueeze(-1)
        else:
            freq_attn, _ = self.self_attn(freq_embed, freq_embed, freq_embed, key_padding_mask=attn_mask)

        freq_attn = freq_attn + freq_embed
        
        freq_conv = freq_attn.transpose(1, 2)
        freq_conv = self.conv1d(freq_conv)
        # zero-out padded frequency positions as an extra safety measure
        freq_conv = freq_conv * freq_mask.unsqueeze(1)
        
        freq_global = self.global_pool(freq_conv).squeeze(-1)
        freq_features = self.fc(freq_global)
        
        return freq_features, freq_conv


# =============================================================================
# Fusion Modules
# =============================================================================

class EarlyFusion(nn.Module):
    """Early Fusion: Project frequency features to spatial map."""
    def __init__(self, freq_dim, spatial_size=256, out_channels=64):
        super().__init__()
        self.spatial_size = spatial_size
        
        self.freq_to_spatial = nn.Sequential(
            nn.Linear(freq_dim, spatial_size * spatial_size // 16),
            nn.ReLU(),
            nn.Linear(spatial_size * spatial_size // 16, spatial_size * spatial_size)
        )
        self.combine_conv = nn.Conv2d(1, out_channels, kernel_size=1)
        
    def forward(self, image, freq_features):
        B = image.shape[0]
        freq_spatial = self.freq_to_spatial(freq_features)
        freq_spatial = freq_spatial.view(B, 1, self.spatial_size, self.spatial_size)
        freq_spatial = self.combine_conv(freq_spatial)
        fused = torch.cat([image, freq_spatial], dim=1)
        return fused


class LateFusion(nn.Module):
    """Late Fusion: Combine at bottleneck."""
    def __init__(self, image_channels, freq_dim, output_channels):
        super().__init__()
        
        self.freq_project = nn.Sequential(
            nn.Linear(freq_dim, output_channels),
            nn.ReLU()
        )
        self.combine = nn.Sequential(
            nn.Conv2d(image_channels + output_channels, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU()
        )
        
    def forward(self, image_bottleneck, freq_features):
        B, C, H, W = image_bottleneck.shape
        freq_proj = self.freq_project(freq_features)
        freq_spatial = freq_proj.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        combined = torch.cat([image_bottleneck, freq_spatial], dim=1)
        fused = self.combine(combined)
        return fused


class CrossModalAttention(nn.Module):
    """Cross-Modal Attention: Use frequency to attend to image features."""
    def __init__(self, image_channels, freq_hidden_dim, attention_dim=64):
        super().__init__()
        
        self.image_proj = nn.Conv2d(image_channels, attention_dim, kernel_size=1)
        self.freq_proj = nn.Linear(freq_hidden_dim, attention_dim)
        self.attention = nn.Sequential(
            nn.Conv2d(attention_dim, attention_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(attention_dim, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, image_features, freq_seq, freq_mask):
        B, C, H, W = image_features.shape
        
        img_proj = self.image_proj(image_features)
        freq_global = (freq_seq * freq_mask.unsqueeze(1)).sum(dim=2) / freq_mask.sum(dim=1, keepdim=True).clamp(min=1)
        freq_proj = self.freq_proj(freq_global)
        freq_spatial = freq_proj.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        
        combined = img_proj + freq_spatial
        attention_weights = self.attention(combined)
        attended = image_features * attention_weights
        
        return attended, attention_weights


class FiLM(nn.Module):
    """Feature-wise Linear Modulation."""
    def __init__(self, freq_dim, num_channels):
        super().__init__()
        self.gamma = nn.Linear(freq_dim, num_channels)
        self.beta = nn.Linear(freq_dim, num_channels)
        
    def forward(self, image_features, freq_features):
        gamma = self.gamma(freq_features).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta(freq_features).unsqueeze(-1).unsqueeze(-1)
        return gamma * image_features + beta


# =============================================================================
# Multimodal Attention U-Net
# =============================================================================

class MultimodalAttentionUNet(nn.Module):
    """
    Multimodal Attention U-Net with configurable fusion strategy.
    
    Fusion types: 'none', 'early', 'late', 'attention', 'film', 'hybrid'
    """
    
    def __init__(self, 
                 in_channels=400, 
                 out_channels=4,
                 filters=[64, 128, 256, 512],
                 att_channels=64,
                 kernel_size=[3, 3, 3, 3],
                 max_freqs=60,
                 freq_embed_dim=128,
                 freq_output_dim=512,
                 fusion_type='late'):
        super().__init__()
        
        self.fusion_type = fusion_type
        self.filters = filters
        
        # Frequency encoder (only if using fusion)
        if fusion_type != 'none':
            self.freq_encoder = FrequencyEncoder(
                max_freqs=max_freqs,
                embed_dim=freq_embed_dim,
                hidden_dim=256,
                output_dim=freq_output_dim
            )
        
        # Early fusion
        if fusion_type == 'early':
            self.early_fusion = EarlyFusion(freq_output_dim, spatial_size=256, out_channels=64)
            in_channels = in_channels + 64
        
        self.conv = nn.Conv2d(in_channels, 64, kernel_size=1, stride=1)
        enc_in_channels = 64
        
        # Encoder
        self.encoder = nn.ModuleList()
        for f, k in zip(filters, kernel_size):
            self.encoder.append(ResBlock(enc_in_channels, f, k))
            enc_in_channels = f
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bottleneck
        if fusion_type == 'late':
            self.late_fusion = LateFusion(filters[-1], freq_output_dim, filters[-1])
        self.bottom = ResBlock(filters[-1], filters[-1], kernel_size[-1])
        
        # Cross-modal attention
        if fusion_type in ['attention', 'hybrid']:
            self.cross_attentions = nn.ModuleList()
            for f in filters[::-1]:
                self.cross_attentions.append(CrossModalAttention(f, 256, attention_dim=64))
        
        # FiLM modulation
        if fusion_type in ['film', 'hybrid']:
            self.film_layers = nn.ModuleList()
            for f in filters[::-1]:
                self.film_layers.append(FiLM(freq_output_dim, f))
        
        # Decoder
        self.attentions = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        
        prev_channel = filters[-1]
        decoder_filters = filters[::-1]
        decoder_kernels = kernel_size[::-1]
        
        for f, k in zip(decoder_filters, decoder_kernels):
            self.attentions.append(
                AttentionBlock2d(channels_x=f, channels_g=prev_channel, 
                                attention_channels=att_channels, kernel_size=3)
            )
            self.decoder.append(ResBlock(prev_channel + f, f, k))
            prev_channel = f
        
        self.final_resblock = ResBlock(prev_channel, filters[0], kernel_size[0])
        self.output_conv = nn.Conv2d(filters[0], out_channels, kernel_size=1)
    
    def forward(self, image, frequencies, freq_mask):
        # Encode frequencies
        if self.fusion_type != 'none':
            freq_features, freq_seq = self.freq_encoder(frequencies, freq_mask)
        else:
            freq_features, freq_seq = None, None
        
        # Early fusion
        if self.fusion_type == 'early':
            image = self.early_fusion(image, freq_features)
        
        x = self.conv(image)
        
        # Encoder
        skips = []
        for resblock in self.encoder:
            x = resblock(x)
            skips.append(x)
            x = self.pool(x)
        
        # Bottleneck
        x = self.bottom(x)
        
        # Late fusion
        if self.fusion_type == 'late':
            x = self.late_fusion(x, freq_features)
        
        # Decoder
        for i, (resblock, attn_block) in enumerate(zip(self.decoder, self.attentions)):
            skip = skips.pop()
            
            if self.fusion_type in ['attention', 'hybrid']:
                skip, _ = self.cross_attentions[i](skip, freq_seq, freq_mask)
            
            attn_skip, _ = attn_block(x, skip)
            
            if self.fusion_type in ['film', 'hybrid']:
                attn_skip = self.film_layers[i](attn_skip, freq_features)
            
            x = self.up(x)
            x = torch.cat((x, attn_skip), dim=1)
            x = resblock(x)
        
        x = self.final_resblock(x)
        x = self.output_conv(x)
        
        return x


# =============================================================================
# Training Functions
# =============================================================================

def train_one_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    total = 0
    
    for batch in loader:
        image = batch['image'].to(device)
        frequencies = batch['frequencies'].to(device)
        freq_mask = batch['freq_mask'].to(device)
        target = batch['target'].to(device)
        
        optimizer.zero_grad()
        output = model(image, frequencies, freq_mask)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * image.size(0)
        total += image.size(0)
    
    return running_loss / total if total > 0 else 0.0


def evaluate(model, loader, criterion, device):
    """Evaluate model on validation set."""
    model.eval()
    running_loss = 0.0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in loader:
            image = batch['image'].to(device)
            frequencies = batch['frequencies'].to(device)
            freq_mask = batch['freq_mask'].to(device)
            target = batch['target'].to(device)
            
            output = model(image, frequencies, freq_mask)
            loss = criterion(output, target)
            
            running_loss += loss.item() * image.size(0)
            total += image.size(0)
            
            all_preds.append(output.cpu())
            all_targets.append(target.cpu())
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_preds_binary = (torch.sigmoid(all_preds) > 0.5).float()
    
    dice_scores = []
    for c in range(4):
        intersection = (all_preds_binary[:, c] * all_targets[:, c]).sum()
        union = all_preds_binary[:, c].sum() + all_targets[:, c].sum()
        dice = (2 * intersection + 1e-6) / (union + 1e-6)
        dice_scores.append(dice.item())
    
    avg_loss = running_loss / total if total > 0 else 0.0
    avg_dice = np.mean(dice_scores)
    
    return avg_loss, avg_dice, dice_scores


def train(args):
    """Main training function."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize wandb
    wandb_project = os.environ.get("WANDB_PROJECT", "multimodal-ters")
    wandb_run_name = os.environ.get("WANDB_RUN_NAME", f"fusion_{args.fusion_type}")
    wandb.init(
        project=wandb_project,
        name=wandb_run_name,
        config=vars(args)
    )
    
    # Transform
    transform = transforms.Compose([
        NormalizeVectorized(),
        MinimumToZeroVectorized()
    ])
    
    # Create datasets
    train_dataset = MultimodalTERSDataset(
        hdf5_path=args.train_path,
        num_channels=args.num_channels,
        max_freqs=args.max_freqs,
        t_image=transform,
        train_aug=True
    )
    
    val_dataset = MultimodalTERSDataset(
        hdf5_path=args.val_path,
        num_channels=args.num_channels,
        max_freqs=args.max_freqs,
        t_image=transform,
        train_aug=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    print(f"Dataset sizes: Train={len(train_dataset)}, Val={len(val_dataset)}")
    
    # Create model
    model = MultimodalAttentionUNet(
        in_channels=args.num_channels,
        out_channels=4,
        filters=[64, 128, 256, 512],
        att_channels=64,
        kernel_size=[3, 3, 3, 3],
        max_freqs=args.max_freqs,
        freq_embed_dim=128,
        freq_output_dim=512,
        fusion_type=args.fusion_type
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: fusion_type='{args.fusion_type}', parameters={total_params:,}")
    
    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    criterion = get_loss_function(args.loss_fn)
    
    print(f"Training: epochs={args.epochs}, lr={args.lr}, loss={args.loss_fn}")
    print("-" * 70)
    
    # Training loop
    best_dice = 0.0
    atom_names = ['H', 'C', 'N', 'O']
    
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_dice, dice_per_channel = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_dice)

        if val_dice > best_dice:
            best_dice = val_dice
            save_path = os.path.join(args.save_dir, f'best_multimodal_{args.fusion_type}.pt')
            torch.save(model.state_dict(), save_path)

        dice_str = ", ".join([f"{atom_names[i]}:{d:.3f}" for i, d in enumerate(dice_per_channel)])
        print(f"Epoch {epoch+1:3d}/{args.epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
              f"Dice: {val_dice:.4f} | [{dice_str}]")

        # Log metrics to wandb
        wandb.log({
            "epoch": epoch+1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
            **{f"dice_{atom_names[i]}": dice_per_channel[i] for i in range(4)}
        })
    
    print("-" * 70)
    print(f"Best validation Dice: {best_dice:.4f}")
    
    # Cleanup
    train_dataset.close()
    val_dataset.close()
    
    return best_dice


def compare_fusion_strategies(args):
    """Compare all fusion strategies."""
    fusion_types = ['none', 'early', 'late', 'attention', 'film', 'hybrid']
    results = {}
    wandb_project = os.environ.get("WANDB_PROJECT", "multimodal-ters")
    wandb_run_name = os.environ.get("WANDB_RUN_NAME", "fusion_comparison")
    wandb.init(project=wandb_project, name=wandb_run_name, config=vars(args))

    for fusion in fusion_types:
        print(f"\n{'='*70}")
        print(f"Training with fusion type: {fusion}")
        print('='*70)

        args.fusion_type = fusion
        args.epochs = 20  # Quick comparison
        best_dice = train(args)
        results[fusion] = best_dice

        # Log best dice for each fusion type
        wandb.log({f"best_dice_{fusion}": best_dice})

    # Summary
    print("\n" + "="*70)
    print("FUSION STRATEGY COMPARISON")
    print("="*70)
    for fusion, dice in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{fusion:12s}: Dice={dice:.4f}")

    # Log all fusion results as a single figure for comparison
    fig, ax = plt.subplots()
    ax.bar(results.keys(), results.values())
    ax.set_ylabel("Best Dice Score")
    ax.set_xlabel("Fusion Type")
    ax.set_title("Fusion Strategy Comparison")
    wandb.log({"fusion_comparison": wandb.Image(fig)})
    plt.close(fig)

    return results


def main():
    parser = argparse.ArgumentParser(description='Multimodal TERS Training')
    
    # Data paths
    parser.add_argument('--train_path', type=str, 
                        default='/scratch/phys/sin/sethih1/Multimodal_TERS/planar_hdf5_0.05/train.h5')
    parser.add_argument('--val_path', type=str,
                        default='/scratch/phys/sin/sethih1/Multimodal_TERS/planar_hdf5_0.05/val.h5')
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    
    # Model config
    parser.add_argument('--fusion_type', type=str, default='late',
                        choices=['none', 'early', 'late', 'attention', 'film', 'hybrid'])
    parser.add_argument('--num_channels', type=int, default=100)
    parser.add_argument('--max_freqs', type=int, default=60)
    
    # Training config
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--loss_fn', type=str, default='dice_loss',
                        choices=['dice_loss', 'bce_loss', 'focal_loss', 'combined_loss'])
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Mode
    parser.add_argument('--compare', action='store_true', help='Compare all fusion strategies')
    
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    if args.compare:
        compare_fusion_strategies(args)
    else:
        train(args)


if __name__ == '__main__':
    main()
