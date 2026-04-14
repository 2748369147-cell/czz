import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch, cv2
import numpy as np
import scipy.io as sio
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from train_step1_fvsc_all import DeepJSCC_System, VSC_System, WarpNet, generate_mask
from train_p4_srm_zeroshot import SRM_Module

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_path = r"C:\Users\admin\Desktop\UCF-101\Biking\v_Biking_g01_c04.avi"
    GOP = 5 # 设置 GOP
    
    cap = cv2.VideoCapture(video_path); frames_rgb = []
    for _ in range(30): # 处理前30帧
        ret, frame = cap.read()
        if not ret: break
        frames_rgb.append(TF.to_tensor(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (320, 240))).unsqueeze(0).to(device))
    cap.release()

    warp_net = WarpNet().to(device)
    flow_model = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).to(device).eval()
    
    i_roi_sys = DeepJSCC_System().to(device); i_roi_sys.load_state_dict(torch.load('fvsc_i_roi.pth', map_location=device, weights_only=True))
    i_roni_sys = DeepJSCC_System().to(device); i_roni_sys.load_state_dict(torch.load('fvsc_i_roni.pth', map_location=device, weights_only=True))
    p_roi_sys = VSC_System().to(device); p_roi_sys.load_state_dict(torch.load('fvsc_p_roi.pth', map_location=device, weights_only=True))
    p_roni_sys = VSC_System().to(device); p_roni_sys.load_state_dict(torch.load('fvsc_p_roni.pth', map_location=device, weights_only=True))
    
    srm_tx = SRM_Module().to(device)
    srm_tx.load_state_dict(torch.load('srm_weights.pth', map_location=device, weights_only=True)['tx'])
    
    i_roi_sys.eval(); i_roni_sys.eval(); p_roi_sys.eval(); p_roni_sys.eval(); srm_tx.eval()

    test_csi = sio.loadmat('test_channel_env.mat')
    cond_pool = torch.tensor(test_csi['test_cond_nums']).float().to(device)

    tx_payloads = []
    print(f"🚀 Tx: 开始编码，共 {len(frames_rgb)} 帧 (含第1帧), GOP={GOP}")
    with torch.no_grad():
        for i in range(len(frames_rgb)):
            curr = frames_rgb[i]
            mask = generate_mask(1, 240, 320, device)
            cond_fb = cond_pool[:, i].unsqueeze(0) 
            
            if i % GOP == 0:
                # 1. I 帧处理 (包含第 0 帧)
                enc_roi = i_roi_sys.encoder(curr * mask)
                enc_roi_remapped = srm_tx(enc_roi, cond_fb) # SRM 保护 I 帧
                
                enc_roni = i_roni_sys.encoder(curr * (1 - mask))
                
                # I 帧特征图尺寸为 15x20，需要合并
                mask_down_i = F.interpolate(mask[:, :1], size=(15, 20), mode='nearest')
                comb_i = enc_roi_remapped * mask_down_i + enc_roni * (1 - mask_down_i)
                
                # 补齐维度以匹配 P 帧 (30x40)，方便统一经过 MATLAB
                tx_int = torch.round(F.pad(comb_i, (0, 20, 0, 15)) * 3.0).to(torch.uint8)
            else:
                # 2. P 帧处理
                prev = frames_rgb[i-1] # 发送端使用真实前一帧作为参考
                f1_r, f2_r = Raft_Small_Weights.DEFAULT.transforms()(prev, curr)
                flow = flow_model(f1_r, f2_r)[-1]
                
                f_roi, r_roi = flow * mask[:, 0:2], (curr * mask) - warp_net(prev * mask, flow * mask[:, 0:2])
                enc_roi = p_roi_sys.encoder(torch.cat([f_roi, r_roi], dim=1))
                enc_roi_remapped = srm_tx(enc_roi, cond_fb) # SRM 保护 P 帧
                
                f_roni, r_roni = flow * (1-mask)[:, 0:2], (curr * (1-mask)) - warp_net(prev * (1-mask), flow * (1-mask)[:, 0:2])
                enc_roni = p_roni_sys.encoder(torch.cat([f_roni, r_roni], dim=1))
                
                # P 帧特征图尺寸为 30x40
                mask_down_p = F.interpolate(mask[:, :1], size=(30, 40), mode='nearest')
                comb_p = enc_roi_remapped * mask_down_p + enc_roni * (1 - mask_down_p)
                tx_int = torch.round(comb_p * 3.0).to(torch.uint8)
                
            tx_payloads.append(tx_int.cpu().numpy())

    tx_symbols = np.concatenate(tx_payloads, axis=0)
    sio.savemat('tx_data_to_matlab.mat', {'tx_symbols': tx_symbols})
    print(f"✅ Tx 打包完成，形状: {tx_symbols.shape}。请运行 MATLAB。")