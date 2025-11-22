
fprintf('\n=== 重构坐标投影与噪声坐标投影的对比分析 ===\n');

reprojection_errors = zeros(n_agents, n_points);  
noise_observation_errors = zeros(n_agents, n_points);  % 噪声观测误差
improvement_ratio = zeros(n_agents, n_points);  % 改善比例

% 每个智能体对每个物体的投影误差
for agent = 1:n_agents
    A_i = A_cell{agent};
    
    % 计算重构坐标的投影
    b_reconstructed = A_i * (x_reconstructed - one_vec);
    homo_coords_reconstructed = b_reconstructed + A_i * one_vec;
    
    % 真实观测坐标
    homo_coords_true = b_true_cell{agent} + A_i * one_vec;
    
    % 噪声观测坐标
    homo_coords_noisy = b_noisy_cell{agent} + A_i * one_vec;
    
    for j = 1:n_points
        % 提取该物体对应的坐标
        idx_start = (j-1)*3 + 1;
        idx_end = j*3;
        
        % 转换为像素坐标
        homo_true = homo_coords_true(idx_start:idx_end);
        homo_noisy = homo_coords_noisy(idx_start:idx_end);
        homo_reconstructed = homo_coords_reconstructed(idx_start:idx_end);
        
        if abs(homo_true(3)) > 1e-6 && abs(homo_noisy(3)) > 1e-6 && abs(homo_reconstructed(3)) > 1e-6
            pixel_true = homo_true(1:2) / homo_true(3);
            pixel_noisy = homo_noisy(1:2) / homo_noisy(3);
            pixel_reconstructed = homo_reconstructed(1:2) / homo_reconstructed(3);
            
            % 计算误差（像素距离）
            noise_observation_errors(agent, j) = norm(pixel_true - pixel_noisy);
            reprojection_errors(agent, j) = norm(pixel_true - pixel_reconstructed);
            
            % 计算改善比例
            if noise_observation_errors(agent, j) > 0
                improvement_ratio(agent, j) = (noise_observation_errors(agent, j) - reprojection_errors(agent, j)) / noise_observation_errors(agent, j) * 100;
            end
        end
    end
end

% 绘制对比分析图
figure('Position', [100, 100, 1800, 1200]);

% 子图1：每个智能体的平均误差对比
subplot(1, 2, 1);
avg_noise_errors = mean(noise_observation_errors, 2);
avg_reproj_errors = mean(reprojection_errors, 2);
x = 1:n_agents;
bar(x, [avg_noise_errors, avg_reproj_errors]);
xlabel('Agent ID');
ylabel('Average Pixel Error');
title('Average Projection Error Comparison');
legend('Noisy Observation', 'Reconstructed Projection', 'Location', 'best');
grid on;

% 在柱状图上添加数值
for i = 1:n_agents
    text(x(i)-0.15, avg_noise_errors(i)+0.01, sprintf('%.3f', avg_noise_errors(i)), 'FontSize', 10);
    text(x(i)+0.15, avg_reproj_errors(i)+0.01, sprintf('%.3f', avg_reproj_errors(i)), 'FontSize', 10);
end

% 子图2：每个物体的平均误差对比
subplot(1, 2, 2);
avg_noise_per_object = mean(noise_observation_errors, 1);
avg_reproj_per_object = mean(reprojection_errors, 1);
plot(1:n_points, avg_noise_per_object, 'r-o', 'LineWidth', 1.5, 'MarkerSize', 4);
hold on;
plot(1:n_points, avg_reproj_per_object, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 4);
xlabel('Object Index');
ylabel('Average Pixel Error');
title('Average Error per Object');
legend('Noisy Observation', 'Reconstructed Projection', 'Location', 'best');
grid on;
figure;

subplot(2, 3, 3);
imagesc(improvement_ratio);
colorbar;

xlabel('Object Index');
ylabel('Agent ID');
title('Improvement Ratio (%)');
set(gca, 'YTick', 1:n_agents);
set(gca, 'XTick', 1:n_points);


% for agent = 1:n_agents
%     for obj = 1:n_points
%         if abs(improvement_ratio(agent, obj)) > 10 % 只显示改善大于10%或恶化大于10%
%             text(obj, agent, sprintf('%.0f%%', improvement_ratio(agent, obj)), ...
%                  'HorizontalAlignment', 'center', 'FontSize', 8, ...
%                  'Color', improvement_ratio(agent, obj) > 0 ? 'white' : 'black');
%         end
%     end
% end
%箱线图
subplot(2, 3, 4);
all_noise_errors = noise_observation_errors(:);
all_reproj_errors = reprojection_errors(:);
boxplot([all_noise_errors, all_reproj_errors], 'Labels', {'Noisy Observation', 'Reconstructed Projection'});
ylabel('Pixel Error');
title('Error Distribution Comparison');
grid on;


subplot(2, 3, 5);
positive_improvements = improvement_ratio(improvement_ratio > 0);
negative_improvements = improvement_ratio(improvement_ratio < 0);

if ~isempty(positive_improvements)
    histogram(positive_improvements, 20, 'FaceColor', 'green', 'FaceAlpha', 0.7);
    hold on;
end
if ~isempty(negative_improvements)
    histogram(abs(negative_improvements), 20, 'FaceColor', 'red', 'FaceAlpha', 0.7);
end
xlabel('Improvement Ratio (%)');
ylabel('Frequency');
title('Improvement Ratio Distribution');
legend('Positive Improvement', 'Negative Improvement (Deterioration)');
grid on;


subplot(2, 3, 6);
[F_noise, X_noise] = ecdf(all_noise_errors);
[F_reproj, X_reproj] = ecdf(all_reproj_errors);
plot(X_noise, F_noise, 'r-', 'LineWidth', 2);
hold on;
plot(X_reproj, F_reproj, 'b-', 'LineWidth', 2);
xlabel('Pixel Error');
ylabel('Cumulative Probability');
title('Cumulative Distribution Function');
legend('Noisy Observation', 'Reconstructed Projection', 'Location', 'southeast');
grid on;


fprintf('\n=== 投影误差统计 ===\n');
fprintf('噪声观测误差统计:\n');
fprintf('  平均值: %.6f 像素\n', mean(all_noise_errors));
fprintf('  标准差: %.6f 像素\n', std(all_noise_errors));
fprintf('  中位数: %.6f 像素\n', median(all_noise_errors));
fprintf('  最大值: %.6f 像素\n', max(all_noise_errors));

fprintf('\n重构投影误差统计:\n');
fprintf('  平均值: %.6f 像素\n', mean(all_reproj_errors));
fprintf('  标准差: %.6f 像素\n', std(all_reproj_errors));
fprintf('  中位数: %.6f 像素\n', median(all_reproj_errors));
fprintf('  最大值: %.6f 像素\n', max(all_reproj_errors));

fprintf('\n改善统计:\n');
total_comparisons = numel(improvement_ratio);
positive_count = sum(improvement_ratio > 0);
negative_count = sum(improvement_ratio < 0);
zero_count = sum(improvement_ratio == 0);

fprintf('  总比较数: %d\n', total_comparisons);
fprintf('  改善情况: %d (%.2f%%)\n', positive_count, positive_count/total_comparisons*100);
fprintf('  恶化情况: %d (%.2f%%)\n', negative_count, negative_count/total_comparisons*100);
fprintf('  无变化: %d (%.2f%%)\n', zero_count, zero_count/total_comparisons*100);

if positive_count > 0
    fprintf('  平均改善比例: %.2f%%\n', mean(improvement_ratio(improvement_ratio > 0)));
    fprintf('  最大改善比例: %.2f%%\n', max(improvement_ratio(:)));
end
if negative_count > 0
    fprintf('  平均恶化比例: %.2f%%\n', mean(improvement_ratio(improvement_ratio < 0)));
    fprintf('  最大恶化比例: %.2f%%\n', min(improvement_ratio(:)));
end

% 鲁棒性指标计算
overall_improvement = (mean(all_noise_errors) - mean(all_reproj_errors)) / mean(all_noise_errors) * 100;
fprintf('\n总体改善指标: %.2f%%\n', overall_improvement);

if overall_improvement > 0
    fprintf('算法表现出良好的去噪效果，平均改善了 %.2f%% 的投影精度。\n', overall_improvement);
else
    fprintf('算法未能有效改善投影精度，需要进一步优化。\n');
end


fprintf('\n=== 典型物体详细对比 ===\n');

[~, max_noise_obj] = max(avg_noise_per_object);
[~, min_noise_obj] = min(avg_noise_per_object);
[~, max_improve_obj] = max(mean(improvement_ratio, 1));

selected_objects = [max_noise_obj, min_noise_obj, max_improve_obj];
object_names = {'最高噪声物体', '最低噪声物体', '最大改善物体'};

for i = 1:length(selected_objects)
    obj_idx = selected_objects(i);
    fprintf('\n%s (物体 %d):\n', object_names{i}, obj_idx);
    fprintf('  平均噪声误差: %.4f 像素\n', avg_noise_per_object(obj_idx));
    fprintf('  平均重构误差: %.4f 像素\n', avg_reproj_per_object(obj_idx));
    fprintf('  平均改善比例: %.2f%%\n', mean(improvement_ratio(:, obj_idx)));
    
    % 各智能体的表现
    for agent = 1:n_agents
        if improvement_ratio(agent, obj_idx) > 0
            fprintf('    智能体 %d: 改善 %.2f%%\n', agent, improvement_ratio(agent, obj_idx));
        else
            fprintf('    智能体 %d: 恶化 %.2f%%\n', agent, improvement_ratio(agent, obj_idx));
        end
    end
end


figure('Position', [100, 100, 1500, 1000]);
for i = 1:length(selected_objects)
    obj_idx = selected_objects(i);
    
    subplot(2, 3, i);
    hold on;
    

    for agent = 1:n_agents
        A_i = A_cell{agent};
        

        idx_start = (obj_idx-1)*3 + 1;
        idx_end = obj_idx*3;
        
        % 真实坐标
        homo_true = b_true_cell{agent}(idx_start:idx_end) + A_i(idx_start:idx_end, :) * one_vec;
        pixel_true = homo_true(1:2) / homo_true(3);
        
        % 噪声坐标
        homo_noisy = b_noisy_cell{agent}(idx_start:idx_end) + A_i(idx_start:idx_end, :) * one_vec;
        pixel_noisy = homo_noisy(1:2) / homo_noisy(3);
        
        % 重构坐标
        b_reconstructed = A_i * (x_reconstructed - one_vec);
        homo_reconstructed = b_reconstructed(idx_start:idx_end) + A_i(idx_start:idx_end, :) * one_vec;
        pixel_reconstructed = homo_reconstructed(1:2) / homo_reconstructed(3);
        
        % 绘制点
        plot(pixel_true(1), pixel_true(2), 'ko', 'MarkerSize', 10, 'LineWidth', 2, 'DisplayName', 'Ground Truth');
        plot(pixel_noisy(1), pixel_noisy(2), 'rx', 'MarkerSize', 8, 'LineWidth', 1.5, 'DisplayName', 'Noisy Observation');
        plot(pixel_reconstructed(1), pixel_reconstructed(2), 'b^', 'MarkerSize', 8, 'LineWidth', 1.5, 'DisplayName', 'Reconstructed');
        
        % 绘制连接线
        plot([pixel_true(1), pixel_noisy(1)], [pixel_true(2), pixel_noisy(2)], 'r--', 'LineWidth', 1);
        plot([pixel_true(1), pixel_reconstructed(1)], [pixel_true(2), pixel_reconstructed(2)], 'b-', 'LineWidth', 1.5);
    end
    
    title(sprintf('%s (Object %d)', object_names{i}, obj_idx));
    xlabel('u (pixels)');
    ylabel('v (pixels)');
    if i == 1
        legend('show', 'Location', 'best');
    end
    grid on;
    axis equal;
end


subplot(2, 3, [4, 6]);
text(0.1, 0.9, sprintf('总体投影精度改善: %.2f%%', overall_improvement), 'FontSize', 14, 'FontWeight', 'bold');
text(0.1, 0.7, sprintf('改善情况: %d/%d (%.1f%%)', positive_count, total_comparisons, positive_count/total_comparisons*100), 'FontSize', 12);
text(0.1, 0.5, sprintf('平均噪声误差: %.4f 像素', mean(all_noise_errors)), 'FontSize', 12);
text(0.1, 0.3, sprintf('平均重构误差: %.4f 像素', mean(all_reproj_errors)), 'FontSize', 12);
text(0.1, 0.1, sprintf('误差减少: %.4f 像素', mean(all_noise_errors) - mean(all_reproj_errors)), 'FontSize', 12);
axis off;
title('Overall Performance Summary');

fprintf('\n投影对比分析完成！\n');