import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
# 导入你第一阶段的FVSC模型
from train_step1_fvsc_all import DeepJSCC_System, VSC_System, WarpNet, UCF101Cached

# ==============================================================================
# 【修复】统一分辨率Transform：和FVSC完全一致，杜绝RAFT坐标偏移
# ==============================================================================
class FixedResolutionTransform:
    def __call__(self, img):
        # 严格匹配FVSC的320x240，无任何自动缩放/填充
        return F.interpolate(img.unsqueeze(0), size=(240, 320), mode='bilinear', align_corners=False).squeeze(0)

# ==============================================================================
# 1. BSC 信道（论文标准）
# ==============================================================================
class BSCChannelForSRM(nn.Module):
    def forward(self, x, ber_map):
        mask = (torch.rand_like(x) < ber_map).float()
        noise = mask * (torch.randint_like(x, -1, 2).float() / 3.0)
        return x + noise.detach()

# ==============================================================================
# 2. SRM 模块 → 100% 论文物理正确
# ==============================================================================
class SRM_Module(nn.Module):
    def __init__(self, K=64, v1=16, v2=8):
        super().__init__()
        self.K = K
        self.v1 = v1
        self.linear1 = nn.Linear(2, v1)
        self.mha = nn.MultiheadAttention(embed_dim=v1, num_heads=v2, batch_first=True)
        self.linear_out = nn.Linear(v1, 1)
        self.sigmoid = nn.Sigmoid()
        pos = torch.arange(K).float() / K
        self.register_buffer('pos_enc', pos.view(1, 1, K, 1))

    def forward(self, symbols, cond_nums):
        B, T, K = symbols.shape
        cond_nums = cond_nums.unsqueeze(1).expand(B, T, self.K)
        inv_cond = 1.0 / (cond_nums + 1e-6)

        x = torch.stack([symbols, inv_cond], dim=-1)
        x = self.linear1(x)
        x = x + self.pos_enc

        att_out, _ = self.mha(x, x, x)
        weight = self.sigmoid(self.linear_out(att_out)).squeeze(-1)
        return symbols * weight

# ==============================================================================
# 【修复】3. 特征↔符号 + 随机交织器（抗频率选择性衰落，论文标准）
# ==============================================================================
def feature_to_symbols(x, K=64, interleave=True):
    B, C, H, W = x.shape
    x = x.permute(0, 2, 3, 1).reshape(B, -1)
    
    # 随机交织：打破空间相邻比特连续映射，提升鲁棒性
    if interleave:
        if not hasattr(feature_to_symbols, 'perm_idx'):
            feature_to_symbols.perm_idx = torch.randperm(x.shape[1], device=x.device)
        x = x[:, feature_to_symbols.perm_idx]
    
    L = x.shape[1]
    pad = (K - L % K) % K
    x = torch.cat([x, torch.zeros(B, pad, device=x.device)], dim=1)
    symbols = x.view(B, -1, K)
    return symbols, L, H, W

def symbols_to_feature(symbols, L, H, W, interleave=True):
    B = symbols.shape[0]
    x = symbols.reshape(B, -1)[:, :L]
    
    # 解交织
    if interleave:
        x = x[:, torch.argsort(feature_to_symbols.perm_idx)]
    
    return x.reshape(B, H, W, -1).permute(0, 3, 1, 2)

# ==============================================================================
# 4. 论文标准区域 Loss
# ==============================================================================
def region_mse(pred, target, mask):
    pixel_mse = F.mse_loss(pred, target, reduction='none')
    masked = pixel_mse * mask.expand_as(pred)
    total = torch.clamp(mask.sum(), min=1e-6)
    return masked.sum() / total

# ==============================================================================
# 5. 训练 I-frame SRM（✅ 同步修复掩码维度）
# ==============================================================================
def train_srm_for_i():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(UCF101Cached("./ucf101_cache"), batch_size=4, shuffle=True)

    i_roi = DeepJSCC_System(ber=0.01).to(device)
    i_roi.load_state_dict(torch.load("fvsc_i_roi.pth", map_location=device, weights_only=True))
    i_roi.eval()
    for p in i_roi.parameters():
        p.requires_grad = False

    srm_tx = SRM_Module(K=64).to(device)
    srm_rx = SRM_Module(K=64).to(device)
    opt = torch.optim.Adam(list(srm_tx.parameters()) + list(srm_rx.parameters()), lr=1e-4)
    bsc = BSCChannelForSRM().to(device)
    transform = FixedResolutionTransform()

    for epoch in range(50):
        total_loss = 0
        for data in loader:
            f2, m = data["f2"].to(device), data["mask"].to(device)
            # 统一分辨率
            f2 = transform(f2)
            m = transform(m).float()
            
            # ✅ 【同步修复】和FVSC完全一致的安全维度处理
            if m.dim() == 3: 
                m = m.unsqueeze(1)
            if m.size(1) == 3: 
                m = m[:, 0:1, :, :]
            
            # 归一化
            if m.max() > 1:
                m /= 255.0

            opt.zero_grad()
            with torch.no_grad():
                feat = i_roi.encoder.get_unquantized_feature(f2 * m)

            symbols, L, H, W = feature_to_symbols(feat, K=64)
            B, T, K = symbols.shape
            
            # ===============✅ 【论文正确】条件数越大 → 信道越差 → BER 越高===============
            cond = torch.exp(torch.rand(B, K, device=device) * 4)  # 条件数
            max_ber = random.random() * 0.2
            # 物理正确公式：BER 与条件数正相关
            ber_map = max_ber * (cond / cond.max()).view(B, 1, K)

            tx = srm_tx(symbols, cond)
            q = torch.round(tx * 3) / 3
            noisy = bsc(q, ber_map)
            rx = srm_rx(noisy, cond)
            rec_feat = symbols_to_feature(rx, L, H, W)
            rec = i_roi.decoder(rec_feat)

            loss = region_mse(rec, f2, m)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"[I-SRM] Epoch {epoch+1:2d} | Loss {avg:.6f}")

    torch.save({"tx": srm_tx.state_dict(), "rx": srm_rx.state_dict()}, "srm_i_roi.pth")

# ==============================================================================
# 6. 训练 P-frame SRM（✅ 同步修复掩码维度）
# ==============================================================================
def train_srm_for_p():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(UCF101Cached("./ucf101_cache"), batch_size=4, shuffle=True)

    i_roi = DeepJSCC_System(ber=0.01).to(device)
    i_roni = DeepJSCC_System(ber=0.01).to(device)
    p_roi = VSC_System(ber=0.01).to(device)

    i_roi.load_state_dict(torch.load("fvsc_i_roi.pth", map_location=device, weights_only=True))
    i_roni.load_state_dict(torch.load("fvsc_i_roni.pth", map_location=device, weights_only=True))
    p_roi.load_state_dict(torch.load("fvsc_p_roi.pth", map_location=device, weights_only=True))

    for m in [i_roi, i_roni, p_roi]:
        m.eval()
        for param in m.parameters():
            param.requires_grad = False

    warp = WarpNet().to(device)
    raft = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).to(device).eval()
    srm_tx = SRM_Module(K=64).to(device)
    srm_rx = SRM_Module(K=64).to(device)
    opt = torch.optim.Adam(list(srm_tx.parameters()) + list(srm_rx.parameters()), lr=1e-4)
    bsc = BSCChannelForSRM().to(device)
    transform = FixedResolutionTransform()

    for epoch in range(50):
        total_loss = 0
        for data in loader:
            f1, f2, m = data["f1"].to(device), data["f2"].to(device), data["mask"].to(device)
            f1 = transform(f1)
            f2 = transform(f2)
            m = transform(m).float()
            
            # ✅ 【同步修复】和FVSC完全一致的安全维度处理
            if m.dim() == 3: 
                m = m.unsqueeze(1)
            if m.size(1) == 3: 
                m = m[:, 0:1, :, :]
            
            # 归一化
            if m.max() > 1:
                m /= 255.0
                
            m2 = m.repeat(1, 2, 1, 1)
            mi = 1 - m

            opt.zero_grad()
            with torch.no_grad():
                r1 = i_roi(f1 * m)
                r1n = i_roni(f1 * mi)
                r1f = r1 + r1n
                flow = raft(r1f, f2)[-1]
                res = f2 - warp(r1f, flow)
                feat_in = torch.cat([flow * m2, res * m], dim=1)
                feat = p_roi.encoder.get_unquantized_feature(feat_in)

            symbols, L, H, W = feature_to_symbols(feat, K=64)
            B, T, K = symbols.shape
            
            # ===============✅ 【论文正确】条件数越大 → 信道越差 → BER 越高===============
            cond = torch.exp(torch.rand(B, K, device=device) * 4)
            max_ber = random.random() * 0.2
            # 物理正确公式
            ber_map = max_ber * (cond / cond.max()).view(B, 1, K)

            tx = srm_tx(symbols, cond)
            q = torch.round(tx * 3) / 3
            noisy = bsc(q, ber_map)
            rx = srm_rx(noisy, cond)
            rec_feat = symbols_to_feature(rx, L, H, W)
            df, dr = p_roi.decoder(rec_feat).split([2, 3], dim=1)
            rec = warp(r1, df) + dr

            loss = region_mse(rec, f2, m)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"[P-SRM] Epoch {epoch+1:2d} | Loss {avg:.6f}")

    torch.save({"tx": srm_tx.state_dict(), "rx": srm_rx.state_dict()}, "srm_p_roi.pth")

# ==============================================================================
# 主程序
# ==============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print(" Starting SRM training (100% aligned with IEEE TWC 2026 ) ")
    print("【✅ 最终修复：BER 与条件数物理关系 + 掩码维度】")
    print("=" * 60)
    print("\nTraining I-frame SRM...")
    train_srm_for_i()
    print("\nTraining P-frame SRM...")
    train_srm_for_p()
    print("\nDone! Saved:")
    print(" srm_i_roi.pth")
    print(" srm_p_roi.pth")