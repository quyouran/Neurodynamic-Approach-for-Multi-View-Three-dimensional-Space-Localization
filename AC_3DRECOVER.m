
fprintf('\nPlotting state estimation for each agent...\n');


for agent = 1:n_agents
    figure('Position', [100, 100, 600, 500]);
    

    x_agent = x_est(:, agent) + one_vec;
    x_agent_3d = reshape(x_agent, [4, 30]);
    

    scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 80, 'bo', 'filled');
    hold on;
    scatter3(x_agent_3d(1,:), x_agent_3d(2,:), x_agent_3d(3,:), 50, 'rx', 'LineWidth', 2);
    
    title(sprintf('Agent %d State Estimation', agent));
    xlabel('X'); ylabel('Y'); zlabel('Z');
    legend('Original Coordinates', 'Agent Estimation', 'Location', 'best');
    grid on;
    axis equal;
end


figure('Position', [100, 100, 1500, 800]);
subplot(2, 3, [1, 2, 3]);
hold on;
colors = lines(n_agents);
for agent = 1:n_agents
    x_agent = x_est(:, agent) + one_vec;
    x_agent_3d = reshape(x_agent, [4, 30]);
    

    scatter3(x_agent_3d(1,:), x_agent_3d(2,:), x_agent_3d(3,:), 40, ...
             'Marker', 'o', 'MarkerFaceColor', colors(agent,:), ...
             'MarkerEdgeColor', colors(agent,:), 'DisplayName', sprintf('Agent %d', agent));
end


scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 100, 'k*', 'LineWidth', 2, 'DisplayName', 'Original Coordinates');

title('Comparison of All Agent State Estimates');
xlabel('X'); ylabel('Y'); zlabel('Z');
legend('show', 'Location', 'best');
grid on;
axis equal;


subplot(2, 3, 4);
agent_errors = zeros(n_agents, 1);
for agent = 1:n_agents
    x_agent = x_est(:, agent) + one_vec;
    x_agent_3d = reshape(x_agent, [4, 30]);
    agent_errors(agent) = mean(vecnorm(x_agent_3d(1:3,:) - points_3d(1:3,:)));
end
bar(agent_errors);
title('Average Reconstruction Error per Agent');
xlabel('Agent ID');
ylabel('Average Error');
grid on;


subplot(2, 3, 5);
plot(1:effective_iter, consensus_error_history(1:effective_iter), 'LineWidth', 2);
title('Consensus Error Convergence Process');
xlabel('Iteration');
ylabel('Consensus Error');
grid on;


subplot(2, 3, 6);
final_agent_diff = zeros(n_agents, 1);
for agent = 1:n_agents
    final_agent_diff(agent) = norm(x_est(:, agent) - mean(x_est, 2));
end
bar(final_agent_diff);
title('Difference Between Agent and Average State');
xlabel('Agent ID');
ylabel('Difference Norm');
grid on;

fprintf('\n=== Reconstruction Error Statistics per Agent ===\n');
for agent = 1:n_agents
    x_agent = x_est(:, agent) + one_vec;
    x_agent_3d = reshape(x_agent, [4, 30]);
    agent_error = vecnorm(x_agent_3d(1:3,:) - points_3d(1:3,:));
    
    fprintf('Agent %d:\n', agent);
    fprintf('  Average Error: %.6f\n', mean(agent_error));
    fprintf('  Maximum Error: %.6f\n', max(agent_error));
    fprintf('  Difference from Average State: %.6f\n', norm(x_est(:, agent) - mean(x_est, 2)));
    

    A_i = A_cell{agent};
    b_reconstructed_agent = A_i * (x_agent - one_vec);
    b_original = b_true_cell{agent};
    obs_error_agent = norm(b_reconstructed_agent - b_original) / norm(b_original);
    fprintf('  Observation Reconstruction Error: %.6f\n', obs_error_agent);
end

fprintf('\n=== Observation Data Reconstruction Verification ===\n');
figure('Position', [100, 100, 1500, 800]);
for agent = 1:n_agents
    subplot(2, 3, agent);
    
    A_i = A_cell{agent};
    

    homo_coords_original = b_true_cell{agent} + A_i * one_vec;
    pixel_original = zeros(2, n_points);
    for i = 1:n_points
        idx = (i-1)*3 + 1;
        homo = homo_coords_original(idx:idx+2);
        if abs(homo(3)) > 1e-6
            pixel_original(:, i) = homo(1:2) / homo(3);
        end
    end
    

    x_agent = x_est(:, agent) + one_vec;
    b_reconstructed_agent = A_i * (x_agent - one_vec);
    homo_coords_recon_agent = b_reconstructed_agent + A_i * one_vec;
    pixel_recon_agent = zeros(2, n_points);
    for i = 1:n_points
        idx = (i-1)*3 + 1;
        homo = homo_coords_recon_agent(idx:idx+2);
        if abs(homo(3)) > 1e-6
            pixel_recon_agent(:, i) = homo(1:2) / homo(3);
        end
    end
    

    b_reconstructed_avg = A_i * (x_reconstructed - one_vec);
    homo_coords_recon_avg = b_reconstructed_avg + A_i * one_vec;
    pixel_recon_avg = zeros(2, n_points);
    for i = 1:n_points
        idx = (i-1)*3 + 1;
        homo = homo_coords_recon_avg(idx:idx+2);
        if abs(homo(3)) > 1e-6
            pixel_recon_avg(:, i) = homo(1:2) / homo(3);
        end
    end
    

    plot(pixel_original(1,:), pixel_original(2,:), 'bo', 'MarkerSize', 8, 'LineWidth', 2, 'DisplayName', 'Original Observation');
    hold on;
    plot(pixel_recon_agent(1,:), pixel_recon_agent(2,:), 'rx', 'MarkerSize', 6, 'LineWidth', 1.5, 'DisplayName', 'Agent Reconstruction');
    plot(pixel_recon_avg(1,:), pixel_recon_avg(2,:), 'g^', 'MarkerSize', 5, 'LineWidth', 1, 'DisplayName', 'Average State Reconstruction');
    
    title(sprintf('Agent %d Observation Reconstruction Comparison', agent));
    xlabel('u (pixels)'); ylabel('v (pixels)');
    legend('show', 'Location', 'best');
    grid on;
    axis equal;
end

figure('Position', [100, 100, 1500, 800]);
hold on;
colors = lines(n_agents);
for agent = 1:n_agents
    x_agent = x_est(:, agent) + one_vec;
    x_agent_3d = reshape(x_agent, [4, 30]);
    

    scatter3(x_agent_3d(1,:), x_agent_3d(2,:), x_agent_3d(3,:), 40, ...
             'Marker', 'o', 'MarkerFaceColor', colors(agent,:), ...
             'MarkerEdgeColor', colors(agent,:), 'DisplayName', sprintf('Agent %d', agent));
end


scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 100, 'k*', 'LineWidth', 2, 'DisplayName', 'Original Point Cloud');

title('Comparison of All Agent State Estimates');
xlabel('X'); ylabel('Y'); zlabel('Z');
legend('show', 'Location', 'best');
grid on;
axis equal;

fprintf('\nSimulation completed!\n');