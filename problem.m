figure('Position', [100, 100, 1200, 800]);
for agent = 1:n_agents
    subplot(2, 3, agent+1);
    A_i = A_cell{agent};
    b_true_agent = b_true_cell{agent};
    b_noisy_agent = b_noisy_cell{agent};
    

    homo_coords_true = b_true_agent + A_i * one_vec;
    homo_coords_noisy = b_noisy_agent + A_i * one_vec;
    

    pixel_true = zeros(2, n_points);
    pixel_noisy = zeros(2, n_points);
    for i = 1:n_points
        idx = (i-1)*3 + 1;

        homo_true = homo_coords_true(idx:idx+2);
        if abs(homo_true(3)) > 1e-6
            pixel_true(:, i) = homo_true(1:2) / homo_true(3);
        end

        homo_noisy = homo_coords_noisy(idx:idx+2);
        if abs(homo_noisy(3)) > 1e-6
            pixel_noisy(:, i) = homo_noisy(1:2) / homo_noisy(3);
        end
    end
    
    plot(pixel_true(1,:), pixel_true(2,:), 'bo', 'MarkerSize', 8, 'LineWidth', 2);
    hold on;
    plot(pixel_noisy(1,:), pixel_noisy(2,:), 'rx', 'MarkerSize', 6, 'LineWidth', 1.5);
    title(sprintf('Agent %d Observations (Pixel Coordinates)', agent));
    xlabel('u (pixels)'); ylabel('v (pixels)');
    legend('True Observations', 'Noisy Observations');
    grid on;
    axis equal;
end
subplot(2, 3, 1);
scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 50, 'filled', 'b');
text(points_3d(1,:), points_3d(2,:), points_3d(3,:), num2str((1:n_points)'), 'FontSize', 8);
title('3D Coordinates of Objects');
xlabel('X'); ylabel('Y'); zlabel('Z');
legend('True Coordinates');
grid on;