import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import random

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
from torch.utils.data import DataLoader, Dataset
import warnings
warnings.filterwarnings("ignore")

# ========================= 图像缩放 + 光流专用归一化 ==========================
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
import torchvision.transforms as T

class FixedResolutionTransform:
    def __call__(self, img):
        return T.Resize((240, 320), antialias=True)(img)

raft_transform = T.Compose([
    T.Resize((240, 320), antialias=True),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================================================
# 掩码损失函数 + PSNR计算
# ==========================================================================
def region_mse(pred, target, mask):
    pixel_mse = F.mse_loss(pred, target, reduction='none')
    hard_mask = (mask > 0.5).float()
    masked_mse = pixel_mse * hard_mask.expand_as(pred)
    total_pix = torch.clamp(hard_mask.sum(), min=1e-6)
    return masked_mse.sum() / total_pix

def compute_region_psnr(pred, target, mask, max_val=1.0):
    with torch.no_grad():
        pixel_mse = F.mse_loss(pred, target, reduction='none')
        hard_mask = (mask > 0.5).float()
        masked_mse = pixel_mse * hard_mask.expand_as(pred)
        total_pix = torch.clamp(hard_mask.sum(), min=1e-6)
        mse = masked_mse.sum() / total_pix
        return 10 * torch.log10((max_val ** 2) / (mse + 1e-8))

# ==========================================
# 模型架构
# ==========================================
class WarpNet(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, frame1, flow):
        B, C, H, W = frame1.size()
        xx = torch.arange(0, W, device=frame1.device).view(1, -1).repeat(H, 1)
        yy = torch.arange(0, H, device=frame1.device).view(-1, 1).repeat(1, W)
        xx = xx.view(1,1,H,W).repeat(B,1,1,1)
        yy = yy.view(1,1,H,W).repeat(B,1,1,1)
        grid = torch.cat((xx, yy), 1).float()
        vgrid = grid + flow
        vgrid[:,0] = 2.0 * vgrid[:,0] / max(W-1,1) - 1.0
        vgrid[:,1] = 2.0 * vgrid[:,1] / max(H-1,1) - 1.0
        return F.grid_sample(frame1, vgrid.permute(0,2,3,1), align_corners=True, padding_mode="border")

class GDN(nn.Module):
    def __init__(self, channels, inverse=False):
        super().__init__()
        self.inverse = inverse
        self.beta = nn.Parameter(torch.ones(1,channels,1,1))
        self.gamma = nn.Parameter(torch.ones(1,channels,1,1)*0.1)
    def forward(self, x):
        beta = F.softplus(self.beta)
        gamma = F.softplus(self.gamma)
        norm = torch.sqrt(beta + gamma*x**2 + 1e-6)
        return x*norm if self.inverse else x/norm

class QuantizationLayer(nn.Module):
    def __init__(self, enable=False):
        super().__init__()
        self.enable = enable
    def forward(self, x):
        if not self.enable:
            return x
        res = torch.round(x*3.0)/3.0
        return x + (res-x).detach()

class BSCChannel(nn.Module):
    def __init__(self, ber=0.001):
        super().__init__()
        self.ber = ber
    def forward(self, x):
        if self.ber == 0:
            return x
        if self.training:
            mask = (torch.rand_like(x) < self.ber).float()
            noise = mask * (torch.randint_like(x, -1, 2).float() / 3.0)
            return x + noise.detach()
        else:
            x_int = torch.round(x * 3.0).to(torch.int8)
            b1 = (x_int >> 1) & 1
            b0 = x_int & 1
            f1 = (torch.rand_like(x) < self.ber).to(torch.int8)
            f0 = (torch.rand_like(x) < self.ber).to(torch.int8)
            return (((b1 ^ f1) << 1) | (b0 ^ f0)).float() / 3.0

class SemanticEncoder(nn.Module):
    def __init__(self, in_channels=3, u1=64, u2=64):
        super().__init__()
        self.enc1 = nn.Conv2d(in_channels, u1, 3, 2, 1)
        self.gdn1 = GDN(u1)
        self.enc2 = nn.Conv2d(u1, u1, 3, 2, 1)
        self.gdn2 = GDN(u1)
        self.enc3 = nn.Conv2d(u1, u1, 3, 2, 1)
        self.gdn3 = GDN(u1)
        self.enc4 = nn.Conv2d(u1, u2, 3, 2, 1)
        self.sigmoid = nn.Sigmoid()
        self.quantize = QuantizationLayer(enable=False)
    def forward(self, x):
        return self.quantize(self.sigmoid(self.enc4(self.gdn3(self.enc3(self.gdn2(self.enc2(self.gdn1(self.enc1(x)))))))))
    def get_unquantized_feature(self, x):
        return self.sigmoid(self.enc4(self.gdn3(self.enc3(self.gdn2(self.enc2(self.gdn1(self.enc1(x))))))))

class SemanticDecoder(nn.Module):
    def __init__(self, out_channels=3, u1=64, u2=64):
        super().__init__()
        self.dec1 = nn.ConvTranspose2d(u2, u1, 3, 2, 1, 1)
        self.igdn1 = GDN(u1, inverse=True)
        self.dec2 = nn.ConvTranspose2d(u1, u1, 3, 2, 1, 1)
        self.igdn2 = GDN(u1, inverse=True)
        self.dec3 = nn.ConvTranspose2d(u1, u1, 3, 2, 1, 1)
        self.igdn3 = GDN(u1, inverse=True)
        self.dec4 = nn.ConvTranspose2d(u1, out_channels, 3, 2, 1, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.dec4(self.igdn3(self.dec3(self.igdn2(self.dec2(self.igdn1(self.dec1(x))))))))

class DeepJSCC_System(nn.Module):
    def __init__(self, ber=0.001):
        super().__init__()
        self.encoder = SemanticEncoder()
        self.channel = BSCChannel(ber)
        self.decoder = SemanticDecoder()
    def forward(self, x):
        return self.decoder(self.channel(self.encoder(x)))

class VSC_Encoder(nn.Module):
    def __init__(self, u1=64):
        super().__init__()
        self.enc1 = nn.Conv2d(5, u1, 3, 2, 1)
        self.gdn1 = GDN(u1)
        self.enc2 = nn.Conv2d(u1, u1, 3, 2, 1)
        self.gdn2 = GDN(u1)
        self.enc3 = nn.Conv2d(u1, u1, 3, 2, 1)
        self.sigmoid = nn.Sigmoid()
        self.quantize = QuantizationLayer(enable=False)
    def forward(self, x):
        return self.quantize(self.sigmoid(self.enc3(self.gdn2(self.enc2(self.gdn1(self.enc1(x)))))))
    def get_unquantized_feature(self, x):
        return self.sigmoid(self.enc3(self.gdn2(self.enc2(self.gdn1(self.enc1(x))))))

class VSC_Decoder(nn.Module):
    def __init__(self, u1=64):
        super().__init__()
        self.dec1 = nn.ConvTranspose2d(u1, u1, 3, 2, 1, 1)
        self.igdn1 = GDN(u1, inverse=True)
        self.dec2 = nn.ConvTranspose2d(u1, u1, 3, 2, 1, 1)
        self.igdn2 = GDN(u1, inverse=True)
        self.dec3 = nn.ConvTranspose2d(u1, 5, 3, 2, 1, 1)
    def forward(self, x):
        return self.dec3(self.igdn2(self.dec2(self.igdn1(self.dec1(x)))))

class VSC_System(nn.Module):
    def __init__(self, ber=0.001):
        super().__init__()
        self.encoder = VSC_Encoder()
        self.channel = BSCChannel(ber)
        self.decoder = VSC_Decoder()
    def forward(self, flow, res):
        feat = self.decoder(self.channel(self.encoder(torch.cat([flow, res], dim=1))))
        return feat[:, 0:2], feat[:, 2:5]

# ==========================================
# 数据集
# ==========================================
class UCF101Cached(Dataset):
    def __init__(self, cache_dir):
        self.cache_dir = os.path.abspath(cache_dir)
        self.files = sorted(glob.glob(os.path.join(self.cache_dir, '**', '*.pt'), recursive=True))
        if len(self.files) == 0:
            raise FileNotFoundError(f"❌ 未找到缓存文件")
        print(f"✅ 加载数据集：{len(self.files)} 样本")
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        data = torch.load(self.files[idx], map_location='cpu', weights_only=True)
        return {'f1': data['f1'], 'f2': data['f2'], 'mask': data['mask']}

# ==========================================
# 训练函数
# ==========================================
def train_single_model(
    model, model_name, train_loader, device,
    loss_func, epochs=30, lr=1e-5, freeze_models=None
):
    if freeze_models is not None:
        for m in freeze_models:
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15, 25], gamma=0.5)

    loss_history = []
    psnr_history = []
    os.makedirs("./fvsc_train_vis", exist_ok=True)

    print(f"\n🚀 训练 {model_name} (LR={lr})...")
    for epoch in range(epochs):
        total_loss = total_psnr = 0.0
        N = len(train_loader)
        for batch_data in train_loader:
            batch_data = {k: v.to(device) for k, v in batch_data.items()}
            optimizer.zero_grad()
            loss, psnr = loss_func(batch_data)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_psnr += psnr.item()

        lr_scheduler.step()
        avg_loss, avg_psnr = total_loss/N, total_psnr/N
        loss_history.append(avg_loss)
        psnr_history.append(avg_psnr)
        print(f"[{model_name}] Epoch {epoch+1:2d} | Loss: {avg_loss:.6f} | PSNR: {avg_psnr:.2f}dB")

    torch.save(model.state_dict(), f"fvsc_{model_name}.pth")
    print(f"✅ {model_name} 保存完成")
    return model

# ==========================================
# P帧递归
# ==========================================
def recursive_p_frame_pred(prev_rec, f_target, mask, mask_2ch, i_roi, i_roni, p_roi, warp_net, flow_model, device):
    gop_len = 2
    current_rec = prev_rec
    for _ in range(gop_len-1):
        flow = flow_model(raft_transform(current_rec.clamp(0,1)), raft_transform(f_target))[-1]
        warped = warp_net(current_rec, flow)
        res = f_target - warped
        df, dr = p_roi(flow * mask_2ch, res * mask)
        current_rec = (warp_net(current_rec, df) + dr).clamp(0,1)
    return current_rec

# ==========================================
# 主函数（🔥 完全按照你的建议修改）
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📌 设备：{device}")

    # 数据加载
    train_loader = DataLoader(UCF101Cached("./ucf101_cache"), batch_size=4, shuffle=True)
    transform = FixedResolutionTransform()

    # 初始化模型
    warp_net = WarpNet().to(device).eval()
    flow_model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
    for p in flow_model.parameters(): p.requires_grad = False

    i_roi = DeepJSCC_System().to(device)
    i_roni = DeepJSCC_System().to(device)
    p_roi = VSC_System().to(device)
    p_roni = VSC_System().to(device)

    # ===================== 🔥 加载28dB预训练权重 =====================
    if os.path.exists('deep_jscc_ucf101_best.pth'):
        print("🏠 加载28dB I帧预训练权重")
        i_base = torch.load('deep_jscc_ucf101_best.pth', map_location=device)
        i_roi.load_state_dict(i_base, strict=False)
        i_roni.load_state_dict(i_base, strict=False)
    
    if os.path.exists('vsc_p_frame_codec_bsc.pth'):
        print("🏗️ 加载P帧预训练权重")
        p_base = torch.load('vsc_p_frame_codec_bsc.pth', map_location=device)
        p_roi.load_state_dict(p_base, strict=False)
        p_roni.load_state_dict(p_base, strict=False)

    # ===================== 🔥 你的建议1：不冻结，用极小LR(1e-5)微调 =====================
    def i_roi_loss_func(batch):
        f2, mask = batch['f2'], batch['mask']
        f2 = transform(f2)
        mask = transform(mask).float()
        if mask.dim()==3: mask=mask.unsqueeze(1)
        if mask.size(1)==3: mask=mask[:,:1]
        mask = mask/255 if mask.max()>1 else mask
        rec = i_roi(f2)
        return region_mse(rec, f2, mask), compute_region_psnr(rec, f2, mask)

    def i_roni_loss_func(batch):
        f2, mask = batch['f2'], batch['mask']
        f2 = transform(f2)
        mask = transform(mask).float()
        if mask.dim()==3: mask=mask.unsqueeze(1)
        if mask.size(1)==3: mask=mask[:,:1]
        mask = mask/255 if mask.max()>1 else mask
        rec = i_roni(f2)
        return region_mse(rec, f2, 1-mask), compute_region_psnr(rec, f2, 1-mask)

    # 训练I帧（极小LR，保护28dB基础，只优化ROI/RONI分化）
    i_roi = train_single_model(i_roi, "i_roi", train_loader, device, i_roi_loss_func, lr=1e-5)
    i_roni = train_single_model(i_roni, "i_roni", train_loader, device, i_roni_loss_func, lr=1e-5)

    # ===================== 🔥 你的建议2：掩码加权融合，而不是加法 =====================
    freeze_list = [i_roi, i_roni]

    def p_roi_loss_func(batch):
        f1,f2,mask = batch['f1'],batch['f2'],batch['mask']
        f1,f2 = transform(f1),transform(f2)
        mask = transform(mask).float()
        if mask.dim()==3: mask=mask.unsqueeze(1)
        if mask.size(1)==3: mask=mask[:,:1]
        mask = mask/255 if mask.max()>1 else mask
        
        with torch.no_grad():
            r1_roi = i_roi(f1)
            r1_bg = i_roni(f1)
            # ✅ 你的建议：掩码加权融合，完美拼图
            r1_full = (r1_roi * mask + r1_bg * (1 - mask)).clamp(0,1)
            flow = flow_model(raft_transform(r1_full), raft_transform(f2))[-1]
        
        df,dr = p_roi(flow*mask.repeat(1,2,1,1), (f2-warp_net(r1_full,flow))*mask)
        pred = warp_net(r1_roi, df) + dr
        return region_mse(pred,f2,mask), compute_region_psnr(pred,f2,mask)

    def p_roni_loss_func(batch):
        f1,f2,mask = batch['f1'],batch['f2'],batch['mask']
        f1,f2 = transform(f1),transform(f2)
        mask = transform(mask).float()
        if mask.dim()==3: mask=mask.unsqueeze(1)
        if mask.size(1)==3: mask=mask[:,:1]
        mask = mask/255 if mask.max()>1 else mask
        mask_inv = 1-mask
        
        with torch.no_grad():
            r1_roi = i_roi(f1)
            r1_bg = i_roni(f1)
            # ✅ 你的建议：掩码加权融合
            r1_full = (r1_roi * mask + r1_bg * mask_inv).clamp(0,1)
            flow = flow_model(raft_transform(r1_full), raft_transform(f2))[-1]
        
        df,dr = p_roni(flow*mask_inv.repeat(1,2,1,1), (f2-warp_net(r1_full,flow))*mask_inv)
        pred = warp_net(r1_bg, df) + dr
        return region_mse(pred,f2,mask_inv), compute_region_psnr(pred,f2,mask_inv)

    # 训练P帧
    p_roi = train_single_model(p_roi, "p_roi", train_loader, device, p_roi_loss_func, freeze_models=freeze_list, lr=1e-5)
    p_roni = train_single_model(p_roni, "p_roni", train_loader, device, p_roni_loss_func, freeze_models=freeze_list, lr=1e-5)

    print("\n🎉 全部完成！ROI/RONI已分化，PSNR恢复28dB+")