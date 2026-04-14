clear; clc;
load('tx_data_to_matlab.mat'); 
load('test_channel_env.mat'); % 加载刚才生成的测试信道

[num_frames, C, H_dim, W_dim] = size(tx_symbols); 
tx_data_stream = double(tx_symbols(:)); 

qpsk_modulator = comm.QPSKModulator('BitInput', false);
tx_sig = qpsk_modulator(tx_data_stream);

N_fft = 64; N_tx = 2; N_rx = 2; SNR_dB = 10;
noise_var = 10^(-SNR_dB/10);

block_size = N_fft * N_tx;
pad_len = block_size - mod(length(tx_sig), block_size);
if pad_len == block_size, pad_len = 0; end
tx_sig_padded = [tx_sig; zeros(pad_len, 1)];

N_syms_tx = length(tx_sig_padded) / block_size;
tx_grid = reshape(tx_sig_padded, N_fft, N_syms_tx, N_tx);
rx_grid_zf = zeros(size(tx_grid));

disp('🚀 开始 MIMO 物理层传输 (完全盲测)...');
for s = 1:N_syms_tx
    for k = 1:N_fft
        x_k = squeeze(tx_grid(k, s, :));
        H_k = squeeze(test_H_pool(:, :, k, s)); % 直接使用物理层矩阵
        
        y_k = H_k * x_k + sqrt(noise_var/2) * (randn(N_rx, 1) + 1j*randn(N_rx, 1));
        rx_grid_zf(k, s, :) = pinv(H_k) * y_k; % 零迫
    end
end

rx_zf_stream = rx_grid_zf(:);
rx_zf_stream = rx_zf_stream(1:end-pad_len);

qpsk_demodulator = comm.QPSKDemodulator('BitOutput', false);
rx_data_stream = qpsk_demodulator(rx_zf_stream);

rx_symbols = reshape(rx_data_stream, [num_frames, C, H_dim, W_dim]);
save('rx_data_from_matlab.mat', 'rx_symbols');
disp('✅ MATLAB 仿真完成！请回到 Python 运行 Rx。');