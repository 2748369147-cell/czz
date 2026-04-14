import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
import torchvision.transforms.functional as TF
from torchmetrics.image import PeakSignalNoiseRatio

# ==========================================
# 1. 基础网络结构定义 (从阶段二搬运过来)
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
# 2. 阶段三验证逻辑：发送端 (Tx) 和 接收端 (Rx)
# ==========================================

def run_python_tx():
    """第一步：Python 发送端 - 提取语义并保存为 MATLAB 可读的 .mat 文件"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_path = r"C:\Users\admin\Desktop\UCF-101\Biking\v_Biking_g01_c04.avi"
    
    # 提取视频帧 (假设提取5帧进行测试)
    cap = cv2.VideoCapture(video_path)
    frames_rgb = []
    for _ in range(5):
        ret, frame = cap.read()
        if not ret: break
        frame_resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (320, 240))
        frames_rgb.append(TF.to_tensor(frame_resized).unsqueeze(0).to(device))
    cap.release()

    # 加载模型
    flow_model = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).to(device).eval()
    warp_net = WarpNet().to(device)
    
    # 实例化整个系统，并将 BER 设为 0 (因为物理信道在 MATLAB 里)
    vsc_sys = VSC_System(ber=0.0).to(device)
    try:
        vsc_sys.load_state_dict(torch.load('vsc_p_frame_codec_bsc.pth', map_location=device))
        print("✅ 成功加载阶段二的模型权重！")
    except FileNotFoundError:
        print("❌ 错误：找不到 'vsc_p_frame_codec_bsc.pth'，请确保它在这个代码的同一目录下！")
        return
        
    vsc_sys.eval()
    encoder = vsc_sys.encoder # 只取用编码器部分

    tx_payloads = []
    
    with torch.no_grad():
        for i in range(1, len(frames_rgb)):
            print(f"Tx: 正在编码第 {i} 帧 (P帧)...")
            prev_frame = frames_rgb[i-1]
            curr_frame = frames_rgb[i]
            
            # 提取光流与残差
            f1, f2 = Raft_Small_Weights.DEFAULT.transforms()(prev_frame, curr_frame)
            flow = flow_model(f1, f2)[-1]
            pred = warp_net(prev_frame, flow)
            res = curr_frame - pred
            
            # 编码得到 0.0, 0.33, 0.66, 1.0 (由于量化层的存在)
            quantized_float = encoder(torch.cat([flow, res], dim=1))
            
            # 映射为 0, 1, 2, 3 的整数并转到 CPU
            quantized_int = torch.round(quantized_float * 3.0).to(torch.uint8).cpu().numpy()
            tx_payloads.append(quantized_int)

    # 聚合所有帧的符号并保存为 MATLAB 可读格式
    tx_data_array = np.concatenate(tx_payloads, axis=0) # Shape: [Frames-1, C, H, W]
    sio.savemat('tx_data_to_matlab.mat', {'tx_symbols': tx_data_array})
    print(f"\n🎉 Tx 编码完成！数据已保存到 'tx_data_to_matlab.mat'，形状为: {tx_data_array.shape}。")
    print("👉 下一步：请运行 MATLAB 物理层脚本。")


def run_python_rx():
    """第三步：Python 接收端 - 加载 MATLAB 衰落后的数据并重建视频"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        mat_data = sio.loadmat('rx_data_from_matlab.mat')
        rx_symbols_int = mat_data['rx_symbols'] # Shape: [Frames-1, C, H, W]
        print("✅ 成功读取 MATLAB 传回的数据！")
    except FileNotFoundError:
        print("❌ 错误：找不到 'rx_data_from_matlab.mat'。你是不是还没跑 MATLAB 代码？")
        return
    
    # 转回浮点数张量并归一化到 (0, 1) 范围
    rx_symbols_float = torch.tensor(rx_symbols_int, dtype=torch.float32).to(device) / 3.0
    
    # 加载模型
    warp_net = WarpNet().to(device)
    vsc_sys = VSC_System(ber=0.0).to(device)
    vsc_sys.load_state_dict(torch.load('vsc_p_frame_codec_bsc.pth', map_location=device))
    vsc_sys.eval()
    decoder = vsc_sys.decoder # 只取用解码器部分
    
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    
    # 注意：为了简化这里的 Rx 验证代码，我们假设第一帧 (I帧) 是完美的
    # 实际中你需要用 DeepJSCC_System 传 I 帧，这里我们直接从原视频读第一帧作为基准
    video_path = r"C:\Users\admin\Desktop\UCF-101\Biking\v_Biking_g01_c04.avi"
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    frame_resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (320, 240))
    prev_rec = TF.to_tensor(frame_resized).unsqueeze(0).to(device)
    
    psnr_all = []
    
    print("\nRx: 开始解码并重建视频...")
    with torch.no_grad():
        for idx in range(rx_symbols_float.shape[0]):
            # 逐帧读取真实原图（仅用于计算 PSNR 参照）
            ret, gt_frame = cap.read()
            if not ret: break
            gt_frame_tensor = TF.to_tensor(cv2.resize(cv2.cvtColor(gt_frame, cv2.COLOR_BGR2RGB), (320, 240))).unsqueeze(0).to(device)
            
            # 1. 网络解码出光流和残差
            current_symbol = rx_symbols_float[idx].unsqueeze(0)
            decoded_features = decoder(current_symbol)
            dec_flow = decoded_features[:, 0:2, :, :]
            dec_res = decoded_features[:, 2:5, :, :]
            
            # 2. 运动补偿与残差相加
            pred_rec = warp_net(prev_rec, dec_flow)
            recon = torch.clamp(pred_rec + dec_res, 0, 1)
            
            # 3. 计算 PSNR
            psnr_val = psnr_metric(recon, gt_frame_tensor).item()
            psnr_all.append(psnr_val)
            print(f"帧 {idx+2} 重建完毕，PSNR: {psnr_val:.2f} dB")
            
            prev_rec = recon # 滚雪球：把当前重建帧作为下一帧的参考
            
    cap.release()
    
    # 画出 PSNR 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(range(2, len(psnr_all) + 2), psnr_all, marker='o', linestyle='-', color='b')
    plt.title("MIMO-OFDM Channel Validation (P-Frames PSNR)")
    plt.xlabel("Frame Number")
    plt.ylabel("PSNR (dB)")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    # 🚀 第一次运行：解开 run_python_tx() 的注释，注释掉 run_python_rx()
    # 💥 第二次运行：去跑 MATLAB！
    # 🟢 第三次运行：注释掉 run_python_tx()，解开 run_python_rx() 的注释
    
    run_python_tx()
    # run_python_rx()