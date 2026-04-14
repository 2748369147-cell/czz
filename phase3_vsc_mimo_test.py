import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker # --- 【新增导入】用于纵轴的百分比格式化 ---
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
import torchvision.transforms.functional as TF
from torchmetrics.image import PeakSignalNoiseRatio

# ==========================================
# 1. 基础架构 (WarpNet, GDN, Quantize, BSC)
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
    def forward(self, x): return self.decoder(self.channel(self.encoder(x)))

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
    def forward(self, x): return self.dec3(self.igdn2(self.dec2(self.igdn1(self.dec1(x)))))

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
# 3. 联合仿真：Tx 发送端 (含 GOP 与本地解码)
# ==========================================
def run_python_tx():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_path = r"C:\Users\admin\Desktop\UCF-101\Biking\v_Biking_g01_c04.avi"
    GOP = 2  
    
    cap = cv2.VideoCapture(video_path)
    frames_rgb = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (320, 240))
        frames_rgb.append(TF.to_tensor(frame_resized).unsqueeze(0).to(device))
    cap.release()
    total_frames = len(frames_rgb)
    print(f"Tx: 已读取完整视频，共 {total_frames} 帧。使用 GOP={GOP}")

    raft_weights = Raft_Small_Weights.DEFAULT
    transforms_raft = raft_weights.transforms()
    flow_model = raft_small(weights=raft_weights, progress=False).to(device).eval()
    warp_net = WarpNet().to(device)

    # 载入模型 (加上 weights_only=True 消除安全警告)
    iframe_sys = DeepJSCC_System(u1=64, u2=64, ber=0.0).to(device)
    iframe_sys.load_state_dict(torch.load('deep_jscc_ucf101_best.pth', map_location=device, weights_only=True))
    iframe_sys.eval()

    vsc_sys = VSC_System(ber=0.0).to(device)
    vsc_sys.load_state_dict(torch.load('vsc_p_frame_codec_bsc.pth', map_location=device, weights_only=True))
    vsc_sys.eval()

    tx_payloads = []
    reconstructed_frames_tx = [] 

    with torch.no_grad():
        for idx in range(total_frames):
            curr_frame = frames_rgb[idx]
            
            if idx % GOP == 0: 
                tx_float = iframe_sys.encoder(curr_frame)
                tx_int = torch.round(tx_float * 3.0)
                recon = iframe_sys.decoder(tx_int / 3.0)
                recon = torch.clamp(recon, 0, 1)
                
                # 对 I 帧数据补零对齐
                tx_int_padded = F.pad(tx_int, (0, 20, 0, 15))
                tx_payloads.append(tx_int_padded.to(torch.uint8).cpu().numpy())
            else: 
                prev_rec = reconstructed_frames_tx[idx-1]
                f1, f2 = transforms_raft(prev_rec, curr_frame)
                flow = flow_model(f1, f2)[-1]
                pred = warp_net(prev_rec, flow)
                res = curr_frame - pred
                
                tx_float = vsc_sys.encoder(torch.cat([flow, res], dim=1))
                tx_int = torch.round(tx_float * 3.0)
                
                decoded_features = vsc_sys.decoder(tx_int / 3.0)
                dec_flow = decoded_features[:, 0:2, :, :]
                dec_res  = decoded_features[:, 2:5, :, :]
                
                pred_rec = warp_net(prev_rec, dec_flow)
                recon = torch.clamp(pred_rec + dec_res, 0, 1)
                
                tx_payloads.append(tx_int.to(torch.uint8).cpu().numpy())
                
            reconstructed_frames_tx.append(recon)

    tx_data_array = np.concatenate(tx_payloads, axis=0) 
    sio.savemat('tx_data_to_matlab.mat', {'tx_symbols': tx_data_array})
    print(f"🎉 Tx 编码完成！所有帧已合并，形状为: {tx_data_array.shape}，已保存。")


# ==========================================
# 4. 联合仿真：Rx 接收端 (加重构与视频输出)
# ==========================================
def run_python_rx():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_path = r"C:\Users\admin\Desktop\UCF-101\Biking\v_Biking_g01_c04.avi"
    GOP = 2
    
    cap = cv2.VideoCapture(video_path)
    frames_rgb = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (320, 240))
        frames_rgb.append(TF.to_tensor(frame_resized).unsqueeze(0).to(device))
    cap.release()
    total_frames = len(frames_rgb)

    try:
        mat_data = sio.loadmat('rx_data_from_matlab.mat')
        rx_symbols_int = mat_data['rx_symbols']
    except FileNotFoundError:
        print("❌ 错误：找不到 'rx_data_from_matlab.mat'，请先运行 MATLAB。")
        return
        
    rx_symbols_float = torch.tensor(rx_symbols_int, dtype=torch.float32).to(device) / 3.0
    
    warp_net = WarpNet().to(device)
    
    iframe_sys = DeepJSCC_System(u1=64, u2=64, ber=0.0).to(device)
    iframe_sys.load_state_dict(torch.load('deep_jscc_ucf101_best.pth', map_location=device, weights_only=True))
    iframe_sys.eval()

    vsc_sys = VSC_System(ber=0.0).to(device)
    vsc_sys.load_state_dict(torch.load('vsc_p_frame_codec_bsc.pth', map_location=device, weights_only=True))
    vsc_sys.eval()
    
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    psnr_all = []
    reconstructed_frames_rx = []
    
    print("\nRx: 正在从 MATLAB 衰落数据中解码视频...")
    with torch.no_grad():
        for idx in range(total_frames):
            current_symbol = rx_symbols_float[idx].unsqueeze(0)
            
            if idx % GOP == 0:
                current_symbol_i = current_symbol[:, :, :15, :20]
                recon = iframe_sys.decoder(current_symbol_i)
                recon = torch.clamp(recon, 0, 1)
            else:
                prev_rec = reconstructed_frames_rx[idx-1]
                
                decoded_features = vsc_sys.decoder(current_symbol)
                dec_flow = decoded_features[:, 0:2, :, :]
                dec_res  = decoded_features[:, 2:5, :, :]
                
                pred_rec = warp_net(prev_rec, dec_flow)
                recon = torch.clamp(pred_rec + dec_res, 0, 1)
                
            reconstructed_frames_rx.append(recon)
            psnr_val = psnr_metric(recon, frames_rgb[idx]).item()
            psnr_all.append(psnr_val)

    print("\nRx: 正在生成对比视频...")
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter('full_video_mimo_output.avi', fourcc, 10.0, (640, 240))
    
    for i in range(total_frames):
        orig = (frames_rgb[i][0].permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
        rec = (reconstructed_frames_rx[i][0].permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
        orig = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
        rec = cv2.cvtColor(rec, cv2.COLOR_RGB2BGR)
        
        cv2.putText(orig, f"Original (Frame {i})", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        
        frame_type = "I-Frame" if i % GOP == 0 else "P-Frame"
        color = (0, 255, 255) if i % GOP == 0 else (0, 0, 255)
        cv2.putText(rec, f"{frame_type} | PSNR: {psnr_all[i]:.2f}dB", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        out.write(np.hstack((orig, rec)))
    out.release()
    print("🎬 对比视频生成完毕，文件名为 'full_video_mimo_output.avi'")

    # --- 【新增/修改的绘图部分：双子图展示时序与分布】 ---
    print("\nRx: 正在生成评估图表...")
    # 创建一个 1 行 2 列的画布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 1. 左图：PSNR 随帧数变化的折线图 (原有的图)
    ax1.plot(range(len(psnr_all)), psnr_all, marker='o', linestyle='-', color='b', markersize=4)
    for i in range(0, len(psnr_all), GOP):
        ax1.axvline(x=i, color='r', linestyle='--', alpha=0.4)
        if i == 0: ax1.text(i+1, max(psnr_all), 'I-Frame', color='r', fontsize=9)
        
    ax1.set_title(f"PSNR over Time (GOP={GOP})")
    ax1.set_xlabel("Frame Number")
    ax1.set_ylabel("PSNR (dB)")
    ax1.grid(True, alpha=0.6)

    # 2. 右图：各种 PSNR 分布比例的直方图 (新加的图)
    # 计算权重，使得纵轴为 0~1 的比例 (Proportion)
    weights = np.ones(len(psnr_all)) / len(psnr_all)
    
    # 画直方图：设定柱子数量(bins)和颜色样式
    n, bins, patches = ax2.hist(psnr_all, bins=15, weights=weights, 
                                color='skyblue', edgecolor='black', alpha=0.8)
    
    ax2.set_title("PSNR Distribution Proportion")
    ax2.set_xlabel("PSNR (dB)")
    ax2.set_ylabel("Proportion of Frames")
    
    # 将 Y 轴格式化为百分比形式 (例如 0.2 -> 20%)
    ax2.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    ax2.grid(True, axis='y', alpha=0.6)
    
    # 调整布局防止标签重叠
    plt.tight_layout()
    plt.show()
    # --------------------------------------------------

if __name__ == "__main__":
   # run_python_tx()
   run_python_rx()