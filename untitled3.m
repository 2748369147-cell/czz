% 清理环境
clear; clc;

disp('1. 正在加载 Python 传来的数据...');
load('tx_data_to_matlab.mat'); 
[num_frames, C, H_dim, W_dim] = size(tx_symbols); % 注意不要和信道矩阵H重名

% 将多维数组展平为一维数据流
tx_data_stream = double(tx_symbols(:)); 

disp('2. QPSK 调制...');
qpsk_modulator = comm.QPSKModulator('BitInput', false);
tx_sig = qpsk_modulator(tx_data_stream);

% ==========================================================
% 3. 2x2 MIMO-OFDM 物理层核心处理
% ==========================================================
N_fft = 64;       % OFDM 子载波数
N_tx = 2;         % 发送天线数
N_rx = 2;         % 接收天线数
SNR_dB = 1;      % 信噪比

% 计算噪声方差
noise_var = 10^(-SNR_dB/10);

% (1) 补齐数据长度，使其能被 (N_fft * N_tx) 整除
block_size = N_fft * N_tx;
pad_len = block_size - mod(length(tx_sig), block_size);
if pad_len == block_size
    pad_len = 0;
end
tx_sig_padded = [tx_sig; zeros(pad_len, 1)];

% (2) 串并转换：划分给 2根天线 和 64个子载波
% 维度：[子载波(64), OFDM符号数, 发送天线(2)]
N_syms = length(tx_sig_padded) / block_size;
tx_grid = reshape(tx_sig_padded, N_fft, N_syms, N_tx);

% 预分配接收端网格
rx_grid_zf = zeros(size(tx_grid));

disp(['3. 开始 2x2 MIMO-OFDM 传输仿真 (共 ', num2str(N_syms), ' 个 OFDM 符号)...']);

% (3) 逐个 OFDM 符号过衰落信道
for s = 1:N_syms
    % 模拟频率选择性衰落信道：为64个子载波分别生成独立的 2x2 瑞利衰落矩阵
    % （实际的 3GPP 模型子载波间会有相关性，这里用独立复高斯做基础替代）
    H_channel = (randn(N_rx, N_tx, N_fft) + 1j*randn(N_rx, N_tx, N_fft)) / sqrt(2);
    
    for k = 1:N_fft
        % 取出第 k 个子载波上的发送信号 (2x1 向量)
        x_k = squeeze(tx_grid(k, s, :));
        
        % 取出第 k 个子载波的信道矩阵 (2x2 矩阵)
        H_k = squeeze(H_channel(:, :, k));
        
        % --- 发送过信道 (无噪声) ---
        y_k = H_k * x_k;
        
        % --- 叠加 AWGN 噪声 ---
        noise = sqrt(noise_var/2) * (randn(N_rx, 1) + 1j*randn(N_rx, 1));
        y_k_noisy = y_k + noise;
        
        % ====================================================
        % 零迫 (ZF) 均衡检测
        % 算法: x_hat = pinv(H) * y
        % ====================================================
        W_zf = pinv(H_k);
        x_hat = W_zf * y_k_noisy;
        
        % 将均衡后的信号存入接收网格
        rx_grid_zf(k, s, :) = x_hat;
    end
end

% (4) 并串转换，还原为一维数据流
rx_zf_stream = rx_grid_zf(:);

% 剔除之前为了对齐而补充的零
rx_zf_stream = rx_zf_stream(1:end-pad_len);

% ==========================================================
% 4. QPSK 解调
% ==========================================================
disp('4. 零迫均衡完毕，进行 QPSK 解调...');
qpsk_demodulator = comm.QPSKDemodulator('BitOutput', false);
rx_data_stream = qpsk_demodulator(rx_zf_stream);

% ==========================================================
% 5. 重组维度并传回 Python
% ==========================================================
disp('5. 正在打包数据...');
rx_symbols = reshape(rx_data_stream, [num_frames, C, H_dim, W_dim]);
save('rx_data_from_matlab.mat', 'rx_symbols');

disp('✅ MATLAB MIMO-OFDM 物理层仿真完毕！请回到 Python 运行 Rx 代码。');