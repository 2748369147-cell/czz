import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import glob
import random
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

# ==========================================
# 1. 连续视频帧数据集
# ==========================================
class UCF101ConsecutiveFrames(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.video_paths = glob.glob(os.path.join(root_dir, '**', '*.avi'), recursive=True)
        if len(self.video_paths) == 0:
            print(f"警告: 没有找到视频，请检查路径: {root_dir}")

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame1_np = np.zeros((240, 320, 3), dtype=np.uint8)
        frame2_np = np.zeros((240, 320, 3), dtype=np.uint8)

        if total_frames > 1:
            start_idx = random.randint(0, total_frames - 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
            ret1, img1 = cap.read()
            ret2, img2 = cap.read()
            if ret1 and ret2:
                frame1_np = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
                frame2_np = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
        cap.release()

        from PIL import Image
        f1, f2 = Image.fromarray(frame1_np), Image.fromarray(frame2_np)
        if self.transform:
            f1, f2 = self.transform(f1), self.transform(f2)
        return f1, f2

# ==========================================
# 2. 核心基建 (WarpNet, GDN, 2-bit Quantize, BSC)
# ==========================================
class WarpNet(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, frame1, flow):
        B, C, H, W = frame1.size()
        xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
        yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
        xx, yy = xx.view(1, 1, H, W).repeat(B, 1, 1, 1), yy.view(1, 1, H, W).repeat(B, 1, 1, 1)
        grid = torch.cat((xx, yy), 1).float().to(frame1.device)
        vgrid = grid + flow
        vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :] / max(W - 1, 1) - 1.0
        vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :] / max(H - 1, 1) - 1.0
        return F.grid_sample(frame1, vgrid.permute(0, 2, 3, 1), align_corners=True, padding_mode="border")

class GDN(nn.Module):
    def __init__(self, channels, inverse=False):
        super(GDN, self).__init__()
        self.inverse = inverse
        self.beta = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.1)

    def forward(self, x):
        beta = F.softplus(self.beta)
        gamma = F.softplus(self.gamma)
        norm = torch.sqrt(beta + gamma * (x ** 2) + 1e-6) 
        return x * norm if self.inverse else x / norm

class QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor):
        return torch.round(input_tensor * 3.0) / 3.0
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output

class QuantizationLayer(nn.Module):
    def forward(self, x):
        return QuantizeSTE.apply(x)

class BSC_STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ber):
        if ber == 0: return x
        x_int = torch.round(x * 3.0).to(torch.int8)
        bit1 = (x_int >> 1) & 1
        bit0 = x_int & 1
        flip1 = (torch.rand_like(x, dtype=torch.float32) < ber).to(torch.int8)
        flip0 = (torch.rand_like(x, dtype=torch.float32) < ber).to(torch.int8)
        bit1 = bit1 ^ flip1
        bit0 = bit0 ^ flip0
        x_out_int = (bit1 << 1) | bit0
        return x_out_int.to(torch.float32) / 3.0
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

class BSCChannel(nn.Module):
    def __init__(self, ber=0.01):
        super(BSCChannel, self).__init__()
        self.ber = ber
    def forward(self, x):
        return BSC_STE.apply(x, self.ber)

# ==========================================
# 3. P 帧 VSC 编解码器 (带量化和BSC)
# ==========================================
class VSC_Encoder(nn.Module):
    def __init__(self, in_channels=5, u1=64, u2=64): 
        super().__init__()
        self.enc1 = nn.Conv2d(in_channels, u1, 3, 2, 1)
        self.gdn1 = GDN(u1)
        self.enc2 = nn.Conv2d(u1, u1, 3, 2, 1)
        self.gdn2 = GDN(u1)
        self.enc3 = nn.Conv2d(u1, u2, 3, 2, 1) 
        self.sigmoid = nn.Sigmoid()
        self.quantize = QuantizationLayer()

    def forward(self, x):
        x = self.gdn1(self.enc1(x))
        x = self.gdn2(self.enc2(x))
        x = self.sigmoid(self.enc3(x)) # 压到 (0,1)
        x = self.quantize(x)           # 2-bit 量化
        return x

class VSC_Decoder(nn.Module):
    def __init__(self, in_channels=64, u1=64, out_channels=5): 
        super().__init__()
        self.dec1 = nn.ConvTranspose2d(in_channels, u1, 3, 2, 1, 1)
        self.igdn1 = GDN(u1, inverse=True)
        self.dec2 = nn.ConvTranspose2d(u1, u1, 3, 2, 1, 1)
        self.igdn2 = GDN(u1, inverse=True)
        # 注意：P帧残差和光流有负数，解码器末尾不加 Sigmoid
        self.dec3 = nn.ConvTranspose2d(u1, out_channels, 3, 2, 1, 1) 

    def forward(self, x):
        x = self.igdn1(self.dec1(x))
        x = self.igdn2(self.dec2(x))
        return self.dec3(x)

class VSC_System(nn.Module):
    def __init__(self, ber=0.01):
        super().__init__()
        self.encoder = VSC_Encoder(in_channels=5, u1=64, u2=64)
        self.channel = BSCChannel(ber=ber)
        self.decoder = VSC_Decoder(in_channels=64, u1=64, out_channels=5)

    def forward(self, flow, residual):
        features = torch.cat([flow, residual], dim=1) 
        quantized_symbols = self.encoder(features)
        noisy_symbols = self.channel(quantized_symbols)
        decoded_features = self.decoder(noisy_symbols)
        return decoded_features[:, 0:2, :, :], decoded_features[:, 2:5, :, :]

# ==========================================
# 4. 绘图函数
# ==========================================
def plot_train_val_metrics(history):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(18, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(epochs, history['train_loss'], 'r-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'b--', label='Test Loss')
    plt.title('VSC Phase 2: MSE Loss (BSC)')
    plt.xlabel('Epochs'); plt.grid(True); plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.plot(epochs, history['train_psnr'], 'r-', label='Train PSNR')
    plt.plot(epochs, history['val_psnr'], 'b--', label='Test PSNR')
    plt.title('VSC Phase 2: PSNR (dB)')
    plt.xlabel('Epochs'); plt.grid(True); plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.plot(epochs, history['train_ssim'], 'r-', label='Train SSIM')
    plt.plot(epochs, history['val_ssim'], 'b--', label='Test SSIM')
    plt.title('VSC Phase 2: SSIM')
    plt.xlabel('Epochs'); plt.grid(True); plt.legend()
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 5. 训练循环
# ==========================================
def train_phase2_vsc():
    batch_size = 16
    epochs = 50 
    lr = 1e-4
    ber = 0.01
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([transforms.Resize((240, 320)), transforms.ToTensor()])
    ucf101_path = r"C:\Users\admin\Desktop\UCF-101"
    full_dataset = UCF101ConsecutiveFrames(root_dir=ucf101_path, transform=transform)
    if len(full_dataset) == 0: return

    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    raft_weights = Raft_Small_Weights.DEFAULT
    raft_transforms = raft_weights.transforms()
    flow_model = raft_small(weights=raft_weights, progress=False).to(device).eval()
    for param in flow_model.parameters(): param.requires_grad = False

    model = VSC_System(ber=ber).to(device)
    warp_net = WarpNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion_mse = nn.MSELoss()
    
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    history = {'train_loss':[], 'val_loss':[], 'train_psnr':[], 'val_psnr':[], 'train_ssim':[], 'val_ssim':[]}

    print(f"🚀 启动 VSC 训练 | U1/U2=64 | 2-bit Quantize | BSC BER={ber} ...")
    
    for epoch in range(epochs):
        model.train()
        train_loss, train_psnr, train_ssim = 0, 0, 0
        
        for frame1, frame2 in train_loader:
            frame1, frame2 = frame1.to(device), frame2.to(device)
            with torch.no_grad():
                f1_batch, f2_batch = raft_transforms(frame1, frame2)
                flow = flow_model(f1_batch, f2_batch)[-1]
                warped_f2 = warp_net(frame1, flow)
                raw_residual = frame2 - warped_f2 
            
            optimizer.zero_grad()
            decoded_flow, decoded_residual = model(flow, raw_residual)
            recon_frame2 = warp_net(frame1, decoded_flow) + decoded_residual
            
            loss = criterion_mse(recon_frame2, frame2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_psnr += psnr_metric(recon_frame2.detach(), frame2).item()
            train_ssim += ssim_metric(recon_frame2.detach(), frame2).item()
            
        model.eval()
        val_loss, val_psnr, val_ssim = 0, 0, 0
        with torch.no_grad():
            for frame1, frame2 in val_loader:
                frame1, frame2 = frame1.to(device), frame2.to(device)
                f1_batch, f2_batch = raft_transforms(frame1, frame2)
                flow = flow_model(f1_batch, f2_batch)[-1]
                warped_f2 = warp_net(frame1, flow)
                raw_residual = frame2 - warped_f2 
                
                decoded_flow, decoded_residual = model(flow, raw_residual)
                recon_frame2 = warp_net(frame1, decoded_flow) + decoded_residual
                
                loss = criterion_mse(recon_frame2, frame2)
                val_loss += loss.item()
                val_psnr += psnr_metric(recon_frame2, frame2).item()
                val_ssim += ssim_metric(recon_frame2, frame2).item()

        avg_t_loss = train_loss / len(train_loader); avg_t_psnr = train_psnr / len(train_loader); avg_t_ssim = train_ssim / len(train_loader)
        avg_v_loss = val_loss / len(val_loader); avg_v_psnr = val_psnr / len(val_loader); avg_v_ssim = val_ssim / len(val_loader)
        
        history['train_loss'].append(avg_t_loss); history['val_loss'].append(avg_v_loss)
        history['train_psnr'].append(avg_t_psnr); history['val_psnr'].append(avg_v_psnr)
        history['train_ssim'].append(avg_t_ssim); history['val_ssim'].append(avg_v_ssim)
        
        print(f"Epoch {epoch+1}/{epochs} | Train PSNR: {avg_t_psnr:.4f} | Train SSIM: {avg_t_ssim:.4f} | Test PSNR: {avg_v_psnr:.4f} | Test SSIM: {avg_v_ssim:.4f}")

    torch.save(model.state_dict(), 'vsc_p_frame_codec_bsc.pth')
    print("🎉 训练完成！权重已保存至 vsc_p_frame_codec_bsc.pth。正在生成图表...")
    plot_train_val_metrics(history)

if __name__ == "__main__":
    train_phase2_vsc()