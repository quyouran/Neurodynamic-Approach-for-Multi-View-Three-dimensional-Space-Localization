
dadmm_AA=zeros(120*n_agents,120*n_agents);
dadmm_A=zeros(90*n_agents,120);
dadmm_bbXX=zeros(90*n_agents,1);
x_list=zeros(120*n_agents,1);
for agent = 0:n_agents-1
        dadmm_AA(agent*120+1:agent*120+120,agent*120+1:agent*120+120) = A_cell{agent+1}'*A_cell{agent+1};
        dadmm_bbXX(agent*90+1:agent*90+90,1) = b_noisy_cell{agent+1};
        dadmm_A(90*agent+1:90*agent+90,1:120)=A_cell{agent+1};
end

xxxxx=pinv(dadmm_A)*dadmm_bbXX;

x_ls_reconstructed = mean(xxxxx, 2) + one_vec;
x_ls_3d = reshape(x_ls_reconstructed, [4, n_points]);
ls_reconstruction_error = vecnorm(x_ls_3d(1:3,:) - points_3d(1:3,:));

% 相对误差收敛
figure(1);
effective_dgd_iter = max_iter;
effective_dadmm_iter = max_iter;
effective_consensus_iter = max_iter;
effective_dlm_iter = 30000;

plot(1:effective_iter, error_history(1:effective_iter), 'r-', 'LineWidth', 2, 'DisplayName', 'Our algorithm');
hold on;
plot(1:effective_dgd_iter, dgd_error_history(1:effective_dgd_iter), 'g-', 'LineWidth', 2, 'DisplayName', 'DGD');
plot(1:effective_dadmm_iter, dadmm_error_history(1:effective_dadmm_iter), 'b-', 'LineWidth', 2, 'DisplayName', 'Distributed ADMM');
%plot(1:effective_consensus_iter, consensus_error_history(1:effective_consensus_iter), 'm-', 'LineWidth', 2, 'DisplayName', '一致性LS');
plot(1:effective_dlm_iter, dlm_error_history(1:effective_dlm_iter), 'c-', 'LineWidth', 2, 'DisplayName', 'Distributed Levenberg-Marquardt');
%yline(ls_relative_error, 'k--', 'LineWidth', 2, 'DisplayName', '集中式LS');
xlabel('Iteration');
ylabel(['$$\sum{\frac{||v^j-v||}{||v||}}$$'],'Interpreter','latex');
title('Comparison of relative error convergence of distributed algorithms');
legend('show', 'Location', 'best');
grid on;


figure(2);
semilogy(1:effective_iter, consensus_error_history(1:effective_iter), 'r-', 'LineWidth', 2, 'DisplayName', 'Our algorithm');
hold on;
semilogy(1:effective_dgd_iter, dgd_consensus_history(1:effective_dgd_iter), 'g-', 'LineWidth', 2, 'DisplayName', 'DGD');
semilogy(1:effective_dadmm_iter, dadmm_consensus_history(1:effective_dadmm_iter), 'b-', 'LineWidth', 2, 'DisplayName', 'Distributed ADMM');
%semilogy(1:effective_consensus_iter, consensus_consensus_history(1:effective_consensus_iter), 'm-', 'LineWidth', 2, 'DisplayName', '一致性LS');
semilogy(1:effective_dlm_iter, dlm_consensus_history(1:effective_dlm_iter), 'c-', 'LineWidth', 2, 'DisplayName', 'Distributed Levenberg-Marquardt');
xlabel('Iteration');
ylabel('Consistency error (logarithmic scale)');
title('consistency convergence comparison');
legend('show', 'Location', 'best');
grid on;

% 3D重构结果对比
figure(3);
hold on;
scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 45, 'k', 'filled','DisplayName', 'original coordinate');
scatter3(x_reconstructed_3d(1,:), x_reconstructed_3d(2,:), x_reconstructed_3d(3,:), 40, 'r','filled', 'DisplayName', 'Our algorithm');
scatter3(x_dgd_3d(1,:), x_dgd_3d(2,:), x_dgd_3d(3,:), 38, 'g', 'DisplayName', 'DGD');
scatter3(x_dadmm_3d(1,:), x_dadmm_3d(2,:), x_dadmm_3d(3,:), 34, 'b', 'DisplayName', 'D-ADMM');
scatter3(x_dlm_3d(1,:), x_dlm_3d(2,:), x_dlm_3d(3,:), 32, 'p', 'DisplayName', 'D-LM');
scatter3(x_ls_3d(1,:), x_ls_3d(2,:), x_ls_3d(3,:), 30, 'o', 'DisplayName', 'LS');
%scatter3(x_consensus_3d(1,:), x_consensus_3d(2,:), x_consensus_3d(3,:), 30, 'm', 'filled', 'DisplayName', '一致性LS');
xlabel('X'); ylabel('Y'); zlabel('Z');
title('Comparison of results of different algorithms');
legend('show', 'Location', 'best');
grid on;
axis equal;

% 误差分布对比
figure(4);
% methods = {'Our algorithm', 'DGD', 'Distributed ADMM', 'Distributed Levenberg-Marquardt'};
methods = {'Our algorithm', 'DGD', 'D-ADMM', 'D-LM', 'LS'};
avg_errors_all = [mean(reconstruction_error), mean(dgd_reconstruction_error), ...
                  mean(dadmm_reconstruction_error),... %mean(consensus_reconstruction_error), ...
                  mean(dlm_reconstruction_error),mean(ls_reconstruction_error)];%, mean(ls_reconstruction_error)];
max_errors_all = [max(reconstruction_error), max(dgd_reconstruction_error), ...
                  max(dadmm_reconstruction_error), ...%max(consensus_reconstruction_error), ...
                  max(dlm_reconstruction_error),max(ls_reconstruction_error)];%, max(ls_reconstruction_error)];

bar(1:5, [avg_errors_all; max_errors_all]');
set(gca, 'XTickLabel', methods, 'XTickLabelRotation', 45);
ylabel('error');
title('Comparison of errors of results from different algorithms');
legend('average error', 'maximum error', 'Location', 'best');
grid on;

% % 计算效率对比
% subplot(2, 3, 5);
% iter_counts = [effective_iter, effective_dgd_iter, effective_dadmm_iter, ...
%                effective_consensus_iter, effective_dlm_iter, 1];
% bar(1:6, iter_counts);
% set(gca, 'XTickLabel', methods, 'XTickLabelRotation', 45);
% ylabel('迭代次数');
% title('算法收敛速度对比');
% grid on;
% 
% % 通信效率对比（假设每次迭代都有通信）
% subplot(2, 3, 6);
% communication_cost = iter_counts .* [2, 1, 3, 2, 2, 0];  % 估算的每次迭代通信量
% bar(1:6, communication_cost);
% set(gca, 'XTickLabel', methods, 'XTickLabelRotation', 45);
% ylabel('相对通信成本');
% title('算法通信效率对比');
% grid on;

