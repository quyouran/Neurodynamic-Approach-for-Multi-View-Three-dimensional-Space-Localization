
fprintf('\n=== 观测误差与重构误差对比分析 ===\n');

observation_errors = zeros(n_agents, n_points);
for agent = 1:n_agents
    A_i = A_cell{agent};
    b_true_agent = b_true_cell{agent};
    b_noisy_agent = b_noisy_cell{agent};
    

    for j = 1:n_points
        % 观测数据
        idx_start = (j-1)*3 + 1;
        idx_end = j*3;
        
        b_true_j = b_true_agent(idx_start:idx_end);
        b_noisy_j = b_noisy_agent(idx_start:idx_end);
        
        % 像素坐标
        homo_true = b_true_j + A_i(idx_start:idx_end, :) * one_vec;
        homo_noisy = b_noisy_j + A_i(idx_start:idx_end, :) * one_vec;
        
        if abs(homo_true(3)) > 1e-6 && abs(homo_noisy(3)) > 1e-6
            pixel_true = homo_true(1:2) / homo_true(3);
            pixel_noisy = homo_noisy(1:2) / homo_noisy(3);
            observation_errors(agent, j) = norm(pixel_true - pixel_noisy);
        end
    end
end

% 平均观测误差
avg_observation_error_per_object = mean(observation_errors, 1);

% 计算每个物体的重构误差
reconstruction_error_per_object = vecnorm(x_reconstructed_3d(1:3,:) - points_3d(1:3,:));

% 观测误差与重构误差对比
figure('Position', [100, 100, 1500, 800]);

% 每个智能体的观测误差热力图
subplot(2, 3, [1, 2]);
imagesc(observation_errors);
colorbar;
xlabel('Object Index');
ylabel('Agent ID');
title('Observation Errors per Agent and Object (Pixel Distance)');
set(gca, 'YTick', 1:n_agents);
set(gca, 'XTick', 1:n_points);

for agent = 1:n_agents
    for obj = 1:n_points
        if observation_errors(agent, obj) > 0.1 
            text(obj, agent, sprintf('%.2f', observation_errors(agent, obj)), ...
                 'HorizontalAlignment', 'center', 'FontSize', 8, 'Color', 'white');
        end
    end
end

% 平均观测误差与重构误差对比
subplot(2, 3, 3);
yyaxis left;
bar(avg_observation_error_per_object, 'FaceAlpha', 0.7);
ylabel('Average Observation Error (pixels)');
ylim([0, max(avg_observation_error_per_object)*1.2]);

yyaxis right;
plot(reconstruction_error_per_object, 'r-o', 'LineWidth', 2, 'MarkerSize', 4);
ylabel('Reconstruction Error (3D distance)');
xlabel('Object Index');
title('Observation vs Reconstruction Errors');
legend('Avg Observation Error', 'Reconstruction Error', 'Location', 'best');
grid on;

% 观测误差与重构误差的相关性分析
subplot(2, 3, 4);
scatter(avg_observation_error_per_object, reconstruction_error_per_object, 50, 'filled', 'b');
xlabel('Average Observation Error (pixels)');
ylabel('Reconstruction Error (3D distance)');
title('Correlation: Observation vs Reconstruction Errors');
grid on;

p = polyfit(avg_observation_error_per_object, reconstruction_error_per_object, 1);
y_fit = polyval(p, avg_observation_error_per_object);
hold on;
plot(avg_observation_error_per_object, y_fit, 'r-', 'LineWidth', 2);
legend('Data Points', sprintf('Fit: y = %.3fx + %.3f', p(1), p(2)), 'Location', 'best');


correlation_coeff = corr(avg_observation_error_per_object', reconstruction_error_per_object');
text(0.1, 0.9*max(reconstruction_error_per_object), ...
     sprintf('Correlation: r = %.3f', correlation_coeff), ...
     'FontSize', 12, 'Color', 'red');

% 每个智能体的平均观测误差
subplot(2, 3, 5);
avg_observation_error_per_agent = mean(observation_errors, 2);
bar(avg_observation_error_per_agent);
xlabel('Agent ID');
ylabel('Average Observation Error (pixels)');
title('Average Observation Error per Agent');
grid on;

for i = 1:n_agents
    text(i, avg_observation_error_per_agent(i) + 0.01, ...
         sprintf('%.3f', avg_observation_error_per_agent(i)), ...
         'HorizontalAlignment', 'center', 'FontSize', 10);
end

% 误差统计分布
subplot(2, 3, 6);
boxplot([avg_observation_error_per_object', reconstruction_error_per_object'], ...
        'Labels', {'Observation Error', 'Reconstruction Error'});
ylabel('Error Magnitude');
title('Error Distribution Comparison');
grid on;

stats_text = sprintf(['Observation Error Stats:\n' ...
                     'Mean: %.4f, Std: %.4f\n\n' ...
                     'Reconstruction Error Stats:\n' ...
                     'Mean: %.4f, Std: %.4f'], ...
                     mean(avg_observation_error_per_object), std(avg_observation_error_per_object), ...
                     mean(reconstruction_error_per_object), std(reconstruction_error_per_object));
text(0.5, 0.8*max(reconstruction_error_per_object), stats_text, ...
     'Units', 'normalized', 'FontSize', 10, 'BackgroundColor', 'white');

fprintf('\n=== 详细误差统计 ===\n');
fprintf('观测误差统计 (像素级别):\n');
fprintf('  平均值: %.6f\n', mean(avg_observation_error_per_object));
fprintf('  标准差: %.6f\n', std(avg_observation_error_per_object));
fprintf('  最大值: %.6f (物体 %d)\n', max(avg_observation_error_per_object), find(avg_observation_error_per_object == max(avg_observation_error_per_object), 1));
fprintf('  最小值: %.6f (物体 %d)\n', min(avg_observation_error_per_object), find(avg_observation_error_per_object == min(avg_observation_error_per_object), 1));

fprintf('\n重构误差统计 (三维距离):\n');
fprintf('  平均值: %.6f\n', mean(reconstruction_error_per_object));
fprintf('  标准差: %.6f\n', std(reconstruction_error_per_object));
fprintf('  最大值: %.6f (物体 %d)\n', max(reconstruction_error_per_object), find(reconstruction_error_per_object == max(reconstruction_error_per_object), 1));
fprintf('  最小值: %.6f (物体 %d)\n', min(reconstruction_error_per_object), find(reconstruction_error_per_object == min(reconstruction_error_per_object), 1));

fprintf('\n相关性分析:\n');
fprintf('  观测误差与重构误差的相关系数: %.6f\n', correlation_coeff);
if abs(correlation_coeff) > 0.7
    fprintf('  强相关性: 算法对观测噪声较为敏感\n');
elseif abs(correlation_coeff) > 0.3
    fprintf('  中等相关性: 算法对观测噪声有一定鲁棒性\n');
else
    fprintf('  弱相关性: 算法对观测噪声具有良好鲁棒性\n');
end


fprintf('\n=== 高观测误差物体的重构表现分析 ===\n');
[~, sorted_obs_indices] = sort(avg_observation_error_per_object, 'descend');
num_top = min(5, n_points); 
for i = 1:num_top
    obj_idx = sorted_obs_indices(i);
    fprintf('物体 %d: 观测误差 = %.4f, 重构误差 = %.4f, 重构精度 = %.2f%%\n', ...
            obj_idx, avg_observation_error_per_object(obj_idx), ...
            reconstruction_error_per_object(obj_idx), ...
            (1 - reconstruction_error_per_object(obj_idx)/max(reconstruction_error_per_object)) * 100);
end