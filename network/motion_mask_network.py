
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class MotionMaskNetwork(nn.Module):
    def __init__(self, cfg):
        super(MotionMaskNetwork, self).__init__()
        self.read_config(cfg)
        
        # Hyperparameters
        self.dim = 128
        self.depth = 4
        self.heads = 4
        self.dim_head = 32
        self.mlp_dim = 256
        self.patch_size = 16 
        
        # Image embedding
        # Input depth: (B, 1, H, W)
        self.to_patch_embedding = nn.Sequential(
            nn.Conv2d(1, self.dim, kernel_size=self.patch_size, stride=self.patch_size),
            
        )
        
        # Pose embedding (assume 6DoF or 4x4 flat)
        self.pose_dim = 6 # Assuming 6 parameters for pose? Or 12/16 for matrix.
                          # Based on typical pose nets it might be 6 vector.
                          # I will add a linear layer that projects whatever pose dim to self.dim
        self.pose_proj = nn.Linear(6, self.dim) # Check standard pose dim in codebase

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.dim, nhead=self.heads, dim_feedforward=self.mlp_dim, dropout=0.1, activation='relu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.depth)

        # Positional Embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, 1024, self.dim)) # Max seq len assumption, resize if needed

        # Head
        self.to_mask = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.patch_size**2) # Predict patch logits
        )

    def read_config(self, cfg):
        for attr in cfg.keys(): 
            for k, v in cfg[attr].items():
                setattr(self, k, v)
        if not hasattr(self, 'pose_dim'):
             self.pose_dim = 6

    def forward(self, depth, pose):
        """
        depth: (B, 1, H, W)
        pose: (B, 6) or (B, 4, 4) - we will flatten if needed
        """
        
        # Handle pose shape
        if pose.dim() == 3 and pose.shape[-1] == 4 and pose.shape[-2] == 4:
            # Flatten rotation/translation or just take relevant parts
             # For simplicity, flatten everything? Or extract 6dof is hard without knowing helpers.
             # Let's assume we flatten the matrix if it's a matrix
             pose_flat = pose.view(pose.shape[0], -1)
             # Update proj if needed or rely on config, but for now lets assume config might pass specific pose vector.
             # Actually, better to just project whatever flat dim to `dim`.
             if not hasattr(self, 'pose_proj_dynamic'):
                   self.pose_proj_dynamic = nn.Linear(pose_flat.shape[1], self.dim).to(pose.device)
             pose_emb = self.pose_proj_dynamic(pose_flat).unsqueeze(1) # (B, 1, dim)
        elif pose.dim() == 2:
             if self.pose_proj.in_features != pose.shape[1]:
                 self.pose_proj = nn.Linear(pose.shape[1], self.dim).to(pose.device)
             pose_emb = self.pose_proj(pose).unsqueeze(1)
        else:
             # Fallback
             bs = depth.shape[0]
             pose_emb = torch.zeros(bs, 1, self.dim).to(depth.device)


        # Depth Embedding
        # x: (B, dim, H/p, W/p)
        
        # Handle padding if H, W not divisible by patch_size
        h, w = depth.shape[-2:]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        
        if pad_h > 0 or pad_w > 0:
            depth = F.pad(depth, (0, pad_w, 0, pad_h))
            
        x = self.to_patch_embedding(depth)
        b, c, ph, pw = x.shape # ph, pw are patched h, w
        x = rearrange(x, 'b c h w -> b (h w) c')
        
        # Add Pose info
        # Broadcast pose to all tokens? Or prepend as token?
        # Let's prepend as class token style or just add to all?
        # Prepending is standard for "context"
        
        x = torch.cat((pose_emb, x), dim=1)
        
        # Add pos embedding
        seq_len = x.shape[1]
        if self.pos_embedding.shape[1] < seq_len:
            # Resize or extend - simplistic approach for now
            # Create a new larger pos embedding and copy over specific weights if possible, 
            # or just interpolate. For now, re-initialize larger to avoid errors.
             new_pos_embed = nn.Parameter(torch.randn(1, seq_len, self.dim).to(x.device))
             # Ideally we keep old weights
             new_pos_embed.data[:, :self.pos_embedding.shape[1]] = self.pos_embedding.data
             self.pos_embedding = new_pos_embed
        
        x = x + self.pos_embedding[:, :seq_len, :]

        # Transformer
        x = self.transformer(x)

        # Remove pose token
        x = x[:, 1:, :]

        # Decode to mask
        # (B, L, patch_size**2)
        mask_patches = self.to_mask(x)
        
        # Reshape back to image
        # mask_patches: (B, PH * PW, p*p)
        mask = rearrange(mask_patches, 'b (h w) (p1 p2) -> b 1 (h p1) (w p2)', h=ph, w=pw, p1=self.patch_size, p2=self.patch_size)
        
        # Crop back to original size
        if pad_h > 0 or pad_w > 0:
            mask = mask[:, :, :h, :w]
        
        # Sigmoid for proability
        mask = torch.sigmoid(mask)
        
        return mask
