
fprintf('\n=== 重构坐标投影与噪声坐标投影的对比分析 ===\n');


reprojection_errors = zeros(n_agents, n_points);  % 重构投影误差
noise_observation_errors = zeros(n_agents, n_points);  % 噪声观测误差


for agent = 1:n_agents
    A_i = A_cell{agent};
    

    b_reconstructed = A_i * (x_reconstructed - one_vec);
    homo_coords_reconstructed = b_reconstructed + A_i * one_vec;
    

    homo_coords_true = b_true_cell{agent} + A_i * one_vec;
    

    homo_coords_noisy = b_noisy_cell{agent} + A_i * one_vec;
    
    for j = 1:n_points

        idx_start = (j-1)*3 + 1;
        idx_end = j*3;
        

        homo_true = homo_coords_true(idx_start:idx_end);
        homo_noisy = homo_coords_noisy(idx_start:idx_end);
        homo_reconstructed = homo_coords_reconstructed(idx_start:idx_end);
        
        if abs(homo_true(3)) > 1e-6 && abs(homo_noisy(3)) > 1e-6 && abs(homo_reconstructed(3)) > 1e-6
            pixel_true = homo_true(1:2) / homo_true(3);
            pixel_noisy = homo_noisy(1:2) / homo_noisy(3);
            pixel_reconstructed = homo_reconstructed(1:2) / homo_reconstructed(3);
            

            noise_observation_errors(agent, j) = norm(pixel_true - pixel_noisy);
            reprojection_errors(agent, j) = norm(pixel_true - pixel_reconstructed);
        end
    end
end


selected_objects = [];
object_categories = {};


[~, max_noise_obj] = max(mean(noise_observation_errors, 1));
selected_objects(end+1) = max_noise_obj;
object_categories{end+1} = 'Highest Noise';


[~, min_noise_obj] = min(mean(noise_observation_errors, 1));
selected_objects(end+1) = min_noise_obj;
object_categories{end+1} = 'Lowest Noise';


improvement_per_object = mean(noise_observation_errors - reprojection_errors, 1);
[~, max_improve_obj] = max(improvement_per_object);
selected_objects(end+1) = max_improve_obj;
object_categories{end+1} = 'Best Improvement';


[~, min_improve_obj] = min(improvement_per_object);
selected_objects(end+1) = min_improve_obj;
object_categories{end+1} = 'Worst Improvement';


avg_errors = mean(noise_observation_errors, 1);
[~, avg_obj] = min(abs(avg_errors - median(avg_errors)));
selected_objects(end+1) = avg_obj;
object_categories{end+1} = 'Average Case';


selected_objects = unique(selected_objects);
if length(selected_objects) < 5

    remaining_objects = setdiff(1:n_points, selected_objects);
    additional_objects = remaining_objects(randperm(length(remaining_objects), 5-length(selected_objects)));
    selected_objects = [selected_objects, additional_objects];
    object_categories = object_categories(1:length(selected_objects));
end


figure('Position', [100, 100, 1600, 1000]);

for i = 1:length(selected_objects)
    obj_idx = selected_objects(i);
    
    subplot(2, 3, i);
    

    obj_noise_errors = noise_observation_errors(:, obj_idx);
    obj_reproj_errors = reprojection_errors(:, obj_idx);
    

    plot(1:n_agents, obj_noise_errors, 'r-o', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'r');
    hold on;
    plot(1:n_agents, obj_reproj_errors, 'b-s', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'b');
    

    improvement = obj_noise_errors - obj_reproj_errors;
    avg_improvement = mean(improvement);
    improvement_percentage = (avg_improvement / mean(obj_noise_errors)) * 100;
    

    for agent = 1:n_agents
        if improvement(agent) > 0
            text(agent, max(obj_noise_errors(agent), obj_reproj_errors(agent)) + 0.02, ...
                 sprintf('+%.3f', improvement(agent)), ...
                 'HorizontalAlignment', 'center', 'FontSize', 9, 'Color', 'green', 'FontWeight', 'bold');
        else
            text(agent, max(obj_noise_errors(agent), obj_reproj_errors(agent)) + 0.02, ...
                 sprintf('%.3f', improvement(agent)), ...
                 'HorizontalAlignment', 'center', 'FontSize', 9, 'Color', 'red', 'FontWeight', 'bold');
        end
    end
    
    xlabel('Agent ID');
    ylabel('Pixel Error');
    title(sprintf('Object %d: %s\nAvg Improvement: %.1f%%', obj_idx, object_categories{i}, improvement_percentage));
    legend('Noisy Observation', 'Reconstructed Projection', 'Location', 'best');
    grid on;
    

    y_max = max([obj_noise_errors; obj_reproj_errors]) * 1.15;
    ylim([0, y_max]);
    xlim([0.5, n_agents + 0.5]);
    set(gca, 'XTick', 1:n_agents);
end


subplot(2, 3, 6);
hold on;


overall_noise_mean = mean(noise_observation_errors(:));
overall_reproj_mean = mean(reprojection_errors(:));
overall_improvement = overall_noise_mean - overall_reproj_mean;
overall_improvement_percentage = (overall_improvement / overall_noise_mean) * 100;


categories = {'Noisy Observation', 'Reconstructed Projection'};
means = [overall_noise_mean, overall_reproj_mean];
std_devs = [std(noise_observation_errors(:)), std(reprojection_errors(:))];

bar(1:2, means, 'FaceAlpha', 0.7);
errorbar(1:2, means, std_devs, 'k.', 'LineWidth', 2);


text(1, overall_noise_mean + std_devs(1) + 0.01, sprintf('Mean: %.4f', overall_noise_mean), ...
     'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold');
text(2, overall_reproj_mean + std_devs(2) + 0.01, sprintf('Mean: %.4f', overall_reproj_mean), ...
     'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold');

set(gca, 'XTickLabel', categories);
ylabel('Pixel Error');
title(sprintf('Overall Performance\nImprovement: %.2f%%', overall_improvement_percentage));
grid on;


annotation('textarrow', [0.75, 0.85], [0.5, 0.5], 'String', sprintf('%.1f%% Better', overall_improvement_percentage), ...
           'FontSize', 12, 'FontWeight', 'bold', 'Color', 'green');

fprintf('\n=== 详细误差统计 ===\n');
fprintf('总体噪声观测误差: %.6f ± %.6f 像素\n', overall_noise_mean, std(noise_observation_errors(:)));
fprintf('总体重构投影误差: %.6f ± %.6f 像素\n', overall_reproj_mean, std(reprojection_errors(:)));
fprintf('总体改善: %.6f 像素 (%.2f%%)\n', overall_improvement, overall_improvement_percentage);

fprintf('\n=== 选定物体详细统计 ===\n');
for i = 1:length(selected_objects)
    obj_idx = selected_objects(i);
    obj_noise_mean = mean(noise_observation_errors(:, obj_idx));
    obj_reproj_mean = mean(reprojection_errors(:, obj_idx));
    obj_improvement = obj_noise_mean - obj_reproj_mean;
    obj_improvement_percentage = (obj_improvement / obj_noise_mean) * 100;
    
    fprintf('物体 %d (%s):\n', obj_idx, object_categories{i});
    fprintf('  噪声误差: %.4f ± %.4f 像素\n', obj_noise_mean, std(noise_observation_errors(:, obj_idx)));
    fprintf('  重构误差: %.4f ± %.4f 像素\n', obj_reproj_mean, std(reprojection_errors(:, obj_idx)));
    fprintf('  改善: %.4f 像素 (%.1f%%)\n', obj_improvement, obj_improvement_percentage);
    

    for agent = 1:n_agents
        improvement_agent = noise_observation_errors(agent, obj_idx) - reprojection_errors(agent, obj_idx);
        if improvement_agent > 0
            fprintf('    智能体 %d: 改善 +%.4f 像素\n', agent, improvement_agent);
        else
            fprintf('    智能体 %d: 恶化 %.4f 像素\n', agent, improvement_agent);
        end
    end
    fprintf('\n');
end


fprintf('=== 算法鲁棒性评估 ===\n');
positive_improvements = sum(noise_observation_errors(:) > reprojection_errors(:));
total_comparisons = numel(noise_observation_errors);
success_rate = positive_improvements / total_comparisons * 100;

fprintf('成功改善比例: %d/%d (%.1f%%)\n', positive_improvements, total_comparisons, success_rate);

if success_rate > 70
    fprintf('算法表现出优秀的鲁棒性，在大多数情况下都能有效降低观测噪声的影响。\n');
elseif success_rate > 50
    fprintf('算法表现出良好的鲁棒性，在多数情况下能改善观测精度。\n');
else
    fprintf('算法的鲁棒性有待提升，需要进一步优化以更好地处理观测噪声。\n');
end

fprintf('\n投影对比分析完成！\n');