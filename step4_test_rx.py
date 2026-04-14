import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch, cv2
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF
from torchmetrics.image import PeakSignalNoiseRatio

from train_step1_fvsc_all import DeepJSCC_System, VSC_System, WarpNet, generate_mask
from train_p4_srm_zeroshot import SRM_Module

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_path = r"C:\Users\admin\Desktop\UCF-101\Biking\v_Biking_g01_c04.avi"
    GOP = 5
    
    # 读取视频
    cap = cv2.VideoCapture(video_path)
    frames_rgb = []
    for _ in range(30):
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (320, 240))
        frames_rgb.append(TF.to_tensor(frame_rgb).unsqueeze(0).to(device))
    cap.release()

    # 读取信道数据
    mat_rx = sio.loadmat('rx_data_from_matlab.mat')
    rx_symbols_float = torch.tensor(mat_rx['rx_symbols'], dtype=torch.float32).to(device) / 3.0
    test_csi = sio.loadmat('test_channel_env.mat')
    cond_pool = torch.tensor(test_csi['test_cond_nums']).float().to(device)

    # 加载模型
    warp_net = WarpNet().to(device)
    i_roi_sys = DeepJSCC_System().to(device)
    i_roi_sys.load_state_dict(torch.load('fvsc_i_roi.pth', map_location=device, weights_only=True))
    i_roni_sys = DeepJSCC_System().to(device)
    i_roni_sys.load_state_dict(torch.load('fvsc_i_roni.pth', map_location=device, weights_only=True))
    p_roi_sys = VSC_System().to(device)
    p_roi_sys.load_state_dict(torch.load('fvsc_p_roi.pth', map_location=device, weights_only=True))
    p_roni_sys = VSC_System().to(device)
    p_roni_sys.load_state_dict(torch.load('fvsc_p_roni.pth', map_location=device, weights_only=True))
    srm_rx = SRM_Module().to(device)
    srm_rx.load_state_dict(torch.load('srm_weights.pth', map_location=device, weights_only=True)['rx'])
    
    i_roi_sys.eval()
    i_roni_sys.eval()
    p_roi_sys.eval()
    p_roni_sys.eval()
    srm_rx.eval()
    
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    rec_frames = []
    psnr_list = []

    print("🚀 解码中（仅 FVSC+SRM，真实数据，无模拟）...")
    with torch.no_grad():
        for i in range(len(frames_rgb)):
            curr = frames_rgb[i]
            mask = generate_mask(1, 240, 320, device)
            sym = rx_symbols_float[i].unsqueeze(0)
            cond_fb = cond_pool[:, i].unsqueeze(0)
            
            if i % GOP == 0:
                sym_i = sym[:, :, :15, :20]
                sym_roi_remapped = srm_rx(sym_i, cond_fb)
                rec_roi = i_roi_sys.decoder(sym_roi_remapped)
                rec_roni = i_roni_sys.decoder(sym_i)
                final_rec = torch.clamp((rec_roi * mask) + (rec_roni * (1 - mask)), 0, 1)
            else:
                prev = rec_frames[i-1]
                sym_roi_remapped = srm_rx(sym, cond_fb)
                feat_roi = p_roi_sys.decoder(sym_roi_remapped)
                rec_roi = warp_net(prev * mask, feat_roi[:, 0:2]) + feat_roi[:, 2:5]
                feat_roni = p_roni_sys.decoder(sym)
                rec_roni = warp_net(prev * (1-mask), feat_roni[:, 0:2]) + feat_roni[:, 2:5]
                final_rec = torch.clamp((rec_roi * mask) + (rec_roni * (1 - mask)), 0, 1)
                
            rec_frames.append(final_rec)
            psnr_val = psnr_metric(final_rec, curr).item()
            psnr_list.append(psnr_val)
            print(f"Frame {i} | {'I' if i%GOP==0 else 'P'} | PSNR: {psnr_val:.2f} dB")

    # ================= 绘图：只画真实结果 =================
    plt.figure(figsize=(10, 4))
    plt.plot(psnr_list, label='FVSC+SRM (Real)', color='red', marker='o', markersize=4)
    for i in range(0, len(psnr_list), GOP):
        plt.axvline(x=i, color='green', linestyle=':', alpha=0.6)
    plt.title(f"Real PSNR of FVSC+SRM (GOP={GOP})")
    plt.xlabel("Frame")
    plt.ylabel("PSNR (dB)")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig('fvsc_srm_real_psnr.png')
    plt.show()

    # ================= 输出重建视频 =================
    out = cv2.VideoWriter('fvsc_srm_recon.avi', cv2.VideoWriter_fourcc(*'XVID'), 10.0, (640, 240))
    for i in range(len(frames_rgb)):
        orig = cv2.cvtColor((frames_rgb[i][0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        rec = cv2.cvtColor((rec_frames[i][0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.putText(orig, "Original", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.putText(rec, f"FVSC+SRM {psnr_list[i]:.1f}dB", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        out.write(np.hstack((orig, rec)))
    out.release()

    print("✅ 完成！")