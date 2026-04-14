import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker  # 👈 用来画百分比
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
import torchvision.transforms.functional as TF
from torchmetrics.image import PeakSignalNoiseRatio

# ==========================================
# 1. 基础架构 (WarpNet, GDN, 2-bit Quantize, BSC)
# ==========================================
class WarpNet(nn.Module):
    def __init__(self): super().__init__()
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
    def forward(ctx, input_tensor): return torch.round(input_tensor * 3.0) / 3.0
    @staticmethod
    def backward(ctx, grad_output): return grad_output

class QuantizationLayer(nn.Module):
    def forward(self, x): return QuantizeSTE.apply(x)

class BSC_STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ber):
        if ber == 0: return x
        x_int = torch.round(x * 3.0).to(torch.int8)
        bit1 = (x_int >> 1) & 1
        bit0 = x_int & 1
        flip1 = (torch.rand_like(x, dtype=torch.float32) < ber).to(torch.int8)
        flip0 = (torch.rand_like(x, dtype=torch.float32) < ber).to(torch.int8)
        x_out_int = ((bit1 ^ flip1) << 1) | (bit0 ^ flip0)
        return x_out_int.to(torch.float32) / 3.0
    @staticmethod
    def backward(ctx, grad_output): return grad_output, None

class BSCChannel(nn.Module):
    def __init__(self, ber=0.01):
        super(BSCChannel, self).__init__()
        self.ber = ber
    def forward(self, x): return BSC_STE.apply(x, self.ber)

# ==========================================
# 2. 网络模块：I帧系统 & P帧系统
# ==========================================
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
        self.quantize = QuantizationLayer()
    def forward(self, x):
        return self.quantize(self.sigmoid(self.enc4(self.gdn3(self.enc3(self.gdn2(self.enc2(self.gdn1(self.enc1(x)))))))))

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
    def __init__(self, u1=64, u2=64, ber=0.01):
        super().__init__()
        self.encoder = SemanticEncoder(in_channels=3, u1=u1, u2=u2)
        self.channel = BSCChannel(ber=ber)
        self.decoder = SemanticDecoder(out_channels=3, u1=u1, u2=u2)
    def forward(self, x):
        return self.decoder(self.channel(self.encoder(x)))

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
        return self.quantize(self.sigmoid(self.enc3(self.gdn2(self.enc2(self.gdn1(self.enc1(x)))))))

class VSC_Decoder(nn.Module):
    def __init__(self, in_channels=64, u1=64, out_channels=5): 
        super().__init__()
        self.dec1 = nn.ConvTranspose2d(in_channels, u1, 3, 2, 1, 1)
        self.igdn1 = GDN(u1, inverse=True)
        self.dec2 = nn.ConvTranspose2d(u1, u1, 3, 2, 1, 1)
        self.igdn2 = GDN(u1, inverse=True)
        self.dec3 = nn.ConvTranspose2d(u1, out_channels, 3, 2, 1, 1) 
    def forward(self, x):
        return self.dec3(self.igdn2(self.dec2(self.igdn1(self.dec1(x)))))

class VSC_System(nn.Module):
    def __init__(self, ber=0.01):
        super().__init__()
        self.encoder = VSC_Encoder(in_channels=5, u1=64, u2=64)
        self.channel = BSCChannel(ber=ber)
        self.decoder = VSC_Decoder(in_channels=64, u1=64, out_channels=5)
    def forward(self, flow, residual):
        decoded_features = self.decoder(self.channel(self.encoder(torch.cat([flow, residual], dim=1))))
        return decoded_features[:, 0:2, :, :], decoded_features[:, 2:5, :, :]

# ==========================================
# ✅ 新版本：完整视频 + 循环GOP传输 + 双图输出
# ==========================================
def run_full_video_vsc():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_path = r"C:\Users\admin\Desktop\UCF-101\Biking\v_Biking_g01_c04.avi"
    
    # ======================
    # 🔥 关键：GOP 长度设置
    # ======================
    GOP = 5 # 每5帧刷新一次I帧，防止无限模糊
    
    # 读取完整视频
    cap = cv2.VideoCapture(video_path)
    frames_rgb = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (320, 240))
        frames_rgb.append(TF.to_tensor(frame_resized).unsqueeze(0).to(device))
    cap.release()
    total_frames = len(frames_rgb)
    print(f"✅ 读取完整视频，共 {total_frames} 帧")

    # 加载光流与Warp
    raft_weights = Raft_Small_Weights.DEFAULT
    transforms = raft_weights.transforms()
    flow_model = raft_small(weights=raft_weights, progress=False).to(device).eval()
    warp_net = WarpNet().to(device)

    # 加载模型
    print("⏳ 加载 I帧 & P帧 模型...")
    iframe_sys = DeepJSCC_System(u1=64, u2=64, ber=0.01).to(device)
    iframe_sys.load_state_dict(torch.load('deep_jscc_ucf101_best.pth', map_location=device))
    iframe_sys.eval()

    vsc_sys = VSC_System(ber=0.01).to(device)
    vsc_sys.load_state_dict(torch.load('vsc_p_frame_codec_bsc.pth', map_location=device))
    vsc_sys.eval()

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    psnr_all = []
    reconstructed_frames = []

    with torch.no_grad():
        for idx in range(total_frames):
            print(f"正在处理第 {idx+1}/{total_frames} 帧")

            # ======================
            # ✅ 自动判断 I帧 / P帧
            # ======================
            if idx % GOP == 0:
                # I 帧
                recon = iframe_sys(frames_rgb[idx])
                recon = torch.clamp(recon, 0, 1)
            else:
                # P 帧
                prev_rec = reconstructed_frames[idx-1]
                curr = frames_rgb[idx]
                f1, f2 = transforms(prev_rec, curr)
                flow = flow_model(f1, f2)[-1]
                pred = warp_net(prev_rec, flow)
                res = curr - pred

                dec_flow, dec_res = vsc_sys(flow, res)
                pred_rec = warp_net(prev_rec, dec_flow)
                recon = torch.clamp(pred_rec + dec_res, 0, 1)

            reconstructed_frames.append(recon)
            psnr_all.append(psnr_metric(recon, frames_rgb[idx]).item())

    # 保存完整视频
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter('full_video_output.avi', fourcc, 10.0, (640, 240))
    for i in range(total_frames):
        orig = (frames_rgb[i][0].permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
        rec = (reconstructed_frames[i][0].permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
        orig = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
        rec = cv2.cvtColor(rec, cv2.COLOR_RGB2BGR)
        cv2.putText(orig, f"Original {i}", (10,20), cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
        cv2.putText(rec, f"Rec {psnr_all[i]:.1f}dB", (10,20), cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
        out.write(np.hstack((orig, rec)))
    out.release()

    # ==========================================
    # 📊 原图1：PSNR 时序曲线
    # ==========================================
    plt.figure(figsize=(12,5))
    plt.plot(range(len(psnr_all)), psnr_all)
    plt.title(f"Full Video PSNR (GOP={GOP})")
    plt.xlabel("Frame")
    plt.ylabel("PSNR (dB)")
    plt.grid(True)
    plt.savefig("full_video_psnr.png")

    # ==========================================
    # 📊 新增图2：PSNR 分布直方图（百分比）
    # ==========================================
    plt.figure(figsize=(10,5))
    weights = np.ones_like(psnr_all) / len(psnr_all)
    plt.hist(psnr_all, bins=15, weights=weights, color='skyblue', edgecolor='black')
    plt.title(f"PSNR Distribution (GOP={GOP})")
    plt.xlabel("PSNR (dB)")
    plt.ylabel("Proportion (%)")
    plt.gca().yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    plt.grid(alpha=0.3)
    plt.savefig("psnr_distribution.png")

    plt.show()

if __name__ == "__main__":
    run_full_video_vsc()