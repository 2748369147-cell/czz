clear; clc;
disp('正在生成全新的、未经训练的 2x2 MIMO 瑞利测试信道...');

N_fft = 64; 
N_syms_test = 3000; % 生成足够处理一小段视频的 OFDM 符号池

test_H_pool = (randn(2, 2, N_fft, N_syms_test) + 1j*randn(2, 2, N_fft, N_syms_test)) / sqrt(2);
test_cond_nums = zeros(N_fft, N_syms_test);

for s = 1:N_syms_test
    for k = 1:N_fft
        s_val = svd(squeeze(test_H_pool(:, :, k, s)));
        test_cond_nums(k, s) = max(s_val) / min(s_val);
    end
end

save('test_channel_env.mat', 'test_H_pool', 'test_cond_nums');
disp('✅ 测试信道环境 test_channel_env.mat 已生成！');