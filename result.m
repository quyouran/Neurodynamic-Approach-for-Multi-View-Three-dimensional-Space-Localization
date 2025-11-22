subplot(1, 3, 1);
scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 50, "red", 'filled');
hold on;
xlabel('X'); ylabel('Y'); zlabel('Z');
grid on;

% 重构
scatter3(x_reconstructed_3d(1,:), x_reconstructed_3d(2,:), x_reconstructed_3d(3,:), 50, "cyan", 'filled');
title('3D Object Coordinates Reconstruction');  % 原为 '3D Point Cloud Reconstruction'
legend('Ground Truth Coordinates', 'Reconstructed Coordinates');  % 原为 'Ground Truth', 'Reconstructed Coordinates'
xlabel('X'); ylabel('Y'); zlabel('Z');
grid on;

% 重构误差
subplot(1, 3, 2);
reconstruction_error = vecnorm(x_reconstructed_3d(1:3,:) - points_3d(1:3,:));
bar(reconstruction_error);
title('Reconstruction Error per Object');  % 原为 'Reconstruction Error per Point'
xlabel('Object Index');  % 原为 'Point Index'
ylabel('Euclidean Distance Error');
grid on;

% 每个智能体的重构结果
subplot(1, 3, 3);
hold on;
colors = lines(n_agents);
for agent = 1:n_agents
    % 每个智能体的重构
    x_agent_reconstructed = x_est(:, agent) + one_vec;
    x_agent_3d = reshape(x_agent_reconstructed, [4, n_points]);
    
    % 每个智能体的重构误差
    agent_error = vecnorm(x_agent_3d(1:3,:) - points_3d(1:3,:));
    plot(1:n_points, agent_error, 'Color', colors(agent,:), 'LineWidth', 1.5, ...
         'DisplayName', sprintf('Agent %d', agent));
end

% 平均重构误差作为参考
avg_error = mean(vecnorm(x_reconstructed_3d(1:3,:) - points_3d(1:3,:)));
plot([1, n_points], [avg_error, avg_error], 'k--', 'LineWidth', 2, ...
     'DisplayName', sprintf('Average Error (%.4f)', avg_error));

title('Reconstruction Errors per Agent');
xlabel('Object Index');
ylabel('Euclidean Distance Error');
legend('show');
grid on;
hold off;