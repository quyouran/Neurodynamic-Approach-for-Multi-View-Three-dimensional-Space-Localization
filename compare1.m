%% 14. 分布式最小二乘算法对比
fprintf('\n=== 分布式最小二乘算法对比 ===\n');
x=x;
% 重新定义变量以避免冲突
x_dgd = zeros(120, n_agents);      % 分布式梯度下降
x_dadmm = zeros(120, n_agents);    % 分布式ADMM
x_consensus = zeros(120, n_agents);% 一致性算法
x_dlm = zeros(120, n_agents);      % 分布式Levenberg-Marquardt

% 算法参数
max_iter_dist = 250000;
dist_tol = 1e-6;

%% 14.2 分布式ADMM

fprintf('运行分布式ADMM...\n');
rho_admm = 1.0;      % 惩罚参数
alpha_admm=1.0;    % 过松弛参数

% 初始化变量
z_admm = zeros(120, n_agents);      % 局部拷贝
u_admm = zeros(120, n_agents);      % 对偶变量

dadmm_error_history = zeros(max_iter_dist, 1);
dadmm_consensus_history = zeros(max_iter_dist, 1);

% 预计算每个agent的A^T A和A^T b（局部120x120矩阵和120x1向量）
ATA_cell = cell(n_agents, 1);
ATb_cell = cell(n_agents, 1);
for agent = 1:n_agents
    ATA_cell{agent} = A_cell{agent}' * A_cell{agent};
    ATb_cell{agent} = A_cell{agent}' * b_noisy_cell{agent};
end

% 初始化x_list为列向量形式（120*n_agents x 1）
x_list = zeros(120 * n_agents, 1);

% 预处理拉普拉斯矩阵L_kron的作用（避免直接使用大矩阵）
% 我们只需要知道每个agent的邻居关系

% 获取每个agent的邻居列表
neighbor_indices = cell(n_agents, 1);
for i = 1:n_agents
    neighbor_indices{i} = find(adjacency_matrix(i, :));
end

% 计算每个agent的度（邻居数量）
degree_vec = sum(adjacency_matrix, 2);

% 预计算L_kron作用在向量上的结果函数
% L_kron * x_list 可以分解为每个agent的局部计算

% 初始化lambda_list
lambda_list = zeros(120 * n_agents, 1);

for iter = 1:max_iter_dist
    % 拆解大矩阵乘法为局部计算
    % 原式: x_list - 0.0001*(dadmm_AA*x_list - dadmm_AT*dadmm_bb + rho_admm*L_kron*x_list + L_kron*lambda_list)
    
    % 计算梯度项: grad = dadmm_AA*x_list - dadmm_AT*dadmm_bb
    grad = zeros(120 * n_agents, 1);
    for agent = 1:n_agents
        idx_start = (agent-1)*120 + 1;
        idx_end = agent*120;
        
        % 计算ATA_cell{agent} * x_local (120x120 * 120x1 = 120x1)
        x_local = x_list(idx_start:idx_end);
        grad_local = ATA_cell{agent} * x_local - ATb_cell{agent};
        grad(idx_start:idx_end) = grad_local;
    end
    
    % 计算一致性项: L_kron * x_list
    % L_kron = kron(L, I_120)，其中L是拉普拉斯矩阵
    consensus_grad = zeros(120 * n_agents, 1);
    for i = 1:n_agents
        idx_i_start = (i-1)*120 + 1;
        idx_i_end = i*120;
        
        % L(i,i) * x_i
        consensus_grad(idx_i_start:idx_i_end) = degree_vec(i) * x_list(idx_i_start:idx_i_end);
        
        % 减去邻居的贡献: -sum_{j in N(i)} x_j
        for j = neighbor_indices{i}
            idx_j_start = (j-1)*120 + 1;
            idx_j_end = j*120;
            consensus_grad(idx_i_start:idx_i_end) = consensus_grad(idx_i_start:idx_i_end) - x_list(idx_j_start:idx_j_end);
        end
    end
    
    % 计算对偶项: L_kron * lambda_list
    dual_grad = zeros(120 * n_agents, 1);
    for i = 1:n_agents
        idx_i_start = (i-1)*120 + 1;
        idx_i_end = i*120;
        
        % L(i,i) * lambda_i
        lambda_i = lambda_list(idx_i_start:idx_i_end);
        dual_grad(idx_i_start:idx_i_end) = degree_vec(i) * lambda_i;
        
        % 减去邻居的贡献: -sum_{j in N(i)} lambda_j
        for j = neighbor_indices{i}
            idx_j_start = (j-1)*120 + 1;
            idx_j_end = j*120;
            lambda_j = lambda_list(idx_j_start:idx_j_end);
            dual_grad(idx_i_start:idx_i_end) = dual_grad(idx_i_start:idx_i_end) - lambda_j;
        end
    end
    
    % 更新x_list
    x_list = x_list - 0.0001 * (grad + rho_admm * consensus_grad + dual_grad);
    
    if rem(iter, 100) == 0
        rho_admm = rho_admm + 0.5;
        
        % 更新lambda_list: lambda_list = lambda_list + 0.01 * L_kron * x_list
        % 我们已经计算过consensus_grad = L_kron * x_list
        lambda_list = lambda_list + 0.01 * consensus_grad;
    end
    
    % 提取每个agent的x值
    x_dadmm = zeros(120, n_agents);
    for i = 1:n_agents
        idx_start = (i-1)*120 + 1;
        idx_end = i*120;
        x_dadmm(:, i) = x_list(idx_start:idx_end);
    end
    
    % 计算误差
    avg_x_dadmm = mean(x_dadmm, 2);
    dadmm_error_history(iter) = norm(avg_x_dadmm - x) / norm(x);
    
    % 计算一致性误差
    consensus_err = 0;
    for i = 1:n_agents
        neighbors = neighbor_indices{i};
        for j = neighbors
            if j > i  % 避免重复计算
                consensus_err = consensus_err + norm(x_dadmm(:, i) - x_dadmm(:, j));
            end
        end
    end
    dadmm_consensus_history(iter) = consensus_err;
    
    % 收敛检查
    if iter > max_iter_dist %&& dadmm_consensus_history(iter) < dist_tol && abs(dadmm_error_history(iter) - dadmm_error_history(iter-1)) < 1e-8
        fprintf('分布式ADMM在迭代 %d 收敛\n', iter);
        break;
    end
    
    % 可选：显示进度
    if rem(iter, 10000) == 0
        fprintf('迭代 %d: 误差=%.6f, 一致性误差=%.6f\n', ...
            iter, dadmm_error_history(iter), dadmm_consensus_history(iter));
    end
end

x_dadmm_reconstructed = mean(x_dadmm, 2) + one_vec;
x_dadmm_3d = reshape(x_dadmm_reconstructed, [4, n_points]);
dadmm_reconstruction_error = vecnorm(x_dadmm_3d(1:3,:) - points_3d(1:3,:));

%% 14.1 分布式梯度下降 (DGD)
fprintf('运行分布式梯度下降(DGD)...\n');
alpha_dgd = 0.00012;  % 步长

dgd_error_history = zeros(max_iter_dist, 1);
dgd_consensus_history = zeros(max_iter_dist, 1);

for iter = 1:max_iter_dist
    x_dgd_old = x_dgd;
    
    for agent = 1:n_agents
        A_i = A_cell{agent};
        b_i = b_noisy_cell{agent};
        
        % 计算局部梯度
        grad_local = 2 * A_i' * (A_i * x_dgd(:, agent) - b_i);
        
        % 与邻居平均
        neighbor_avg = zeros(120, 1);
        neighbor_count = 0;
        for neighbor = 1:n_agents
            if adjacency_matrix(agent, neighbor) == 1
                neighbor_avg = neighbor_avg + x_dgd(:, neighbor);
                neighbor_count = neighbor_count + 1;
            end
        end
        if neighbor_count > 0
            neighbor_avg = neighbor_avg / neighbor_count;
        end
        
        % DGD更新
        x_dgd(:, agent) = neighbor_avg - alpha_dgd * grad_local;
    end
    
    % 计算误差
    avg_x_dgd = mean(x_dgd, 2);
    dgd_error_history(iter) = norm(avg_x_dgd - x) / norm(x);
    
    % 计算一致性误差
    consensus_err = 0;
    for i = 1:n_agents
        for j = i+1:n_agents
            if adjacency_matrix(i, j) == 1
                consensus_err = consensus_err + norm(x_dgd(:, i) - x_dgd(:, j));
            end
        end
    end
    dgd_consensus_history(iter) = consensus_err;
    
    % 收敛检查
    if iter > max_iter_dist && dgd_consensus_history(iter) < dist_tol && ...
       abs(dgd_error_history(iter) - dgd_error_history(iter-1)) < 1e-8
        fprintf('DGD在迭代 %d 收敛\n', iter);
        break;
    end
end

x_dgd_reconstructed = mean(x_dgd, 2) + one_vec;
x_dgd_3d = reshape(x_dgd_reconstructed, [4, n_points]);
dgd_reconstruction_error = vecnorm(x_dgd_3d(1:3,:) - points_3d(1:3,:));



% fprintf('运行分布式ADMM...\n');
% rho_admm = 1.0;      % 惩罚参数
% alpha_admm=1.0;    % 过松弛参数
% 
% % 初始化变量
% z_admm = zeros(120, n_agents);      % 局部拷贝
% u_admm = zeros(120, n_agents);      % 对偶变量
% 
% dadmm_error_history = zeros(max_iter_dist, 1);
% dadmm_consensus_history = zeros(max_iter_dist, 1);
% dadmm_AA=zeros(120*n_agents,120*n_agents);
% dadmm_AT=zeros(120*n_agents,90*n_agents);
% dadmm_bb=zeros(90*n_agents,1);
% lambda_list=zeros(120*n_agents,1);
% x_list=zeros(120*n_agents,1);
% for agent = 0:n_agents-1
%         dadmm_AA(agent*120+1:agent*120+120,agent*120+1:agent*120+120) = A_cell{agent+1}'*A_cell{agent+1};
%         dadmm_bb(agent*90+1:agent*90+90,1) = b_noisy_cell{agent+1};
%         dadmm_AT(120*agent+1:120*agent+120,90*agent+1:90*agent+90)=A_cell{agent+1}';
% end
% 
% for iter = 1:max_iter_dist
%     x_list=x_list-0.0001*(dadmm_AA*x_list-dadmm_AT*dadmm_bb+...
%         rho_admm*L_kron*x_list...
%         +L_kron*lambda_list);
% 
%     if(rem(iter,100)==0)
%         rho_admm=rho_admm+0.5;
%         lambda_list=lambda_list+0.01*L_kron*x_list;
%     end
% 
%     % 计算误差
%     for i=0:n_agents-1
%         x_dadmm(:, i+1)=x_list(120*i+1:120*i+120,1);
%     end
%     avg_x_dadmm = mean(x_dadmm, 2);
%     dadmm_error_history(iter) = norm(avg_x_dadmm - x) / norm(x);
% 
%     % 计算一致性误差
%     consensus_err = 0;
%     for i = 1:n_agents
%         for j = i+1:n_agents
%             if adjacency_matrix(i, j) == 1
%                 consensus_err = consensus_err + norm(x_dadmm(:, i) - x_dadmm(:, j));
%             end
%         end
%     end
%     dadmm_consensus_history(iter) = consensus_err;
% 
%     % 收敛检查
%     if iter > 150000 %&& dadmm_consensus_history(iter) < dist_tol && abs(dadmm_error_history(iter) - dadmm_error_history(iter-1)) < 1e-8
%         fprintf('分布式ADMM在迭代 %d 收敛\n', iter);
%         break;
%     end
% end
% 
% x_dadmm_reconstructed = mean(x_dadmm, 2) + one_vec;
% x_dadmm_3d = reshape(x_dadmm_reconstructed, [4, n_points]);
% dadmm_reconstruction_error = vecnorm(x_dadmm_3d(1:3,:) - points_3d(1:3,:));

%% 14.3 分布式一致性最小二乘
fprintf('运行分布式一致性最小二乘...\n');
alpha_consensus = 0.0001;

% 初始化局部估计
local_H = cell(1, n_agents);
local_g = cell(1, n_agents);

for agent = 1:n_agents
    A_i = A_cell{agent};
    local_H{agent} = A_i' * A_i;
    local_g{agent} = -A_i' * b_noisy_cell{agent};
end

consensus_error_history = zeros(max_iter_dist, 1);
consensus_consensus_history = zeros(max_iter_dist, 1);

for iter = 1:max_iter_dist
    x_consensus_old = x_consensus;
    
    for agent = 1:n_agents
        % 与邻居交换信息并平均
        H_avg = local_H{agent};
        g_avg = local_g{agent};
        x_avg = x_consensus(:, agent);
        
        neighbor_count = 1;
        for neighbor = 1:n_agents
            if adjacency_matrix(agent, neighbor) == 1
                H_avg = H_avg + local_H{neighbor};
                g_avg = g_avg + local_g{neighbor};
                x_avg = x_avg + x_consensus(:, neighbor);
                neighbor_count = neighbor_count + 1;
            end
        end
        
        H_avg = H_avg / neighbor_count;
        g_avg = g_avg / neighbor_count;
        x_avg = x_avg / neighbor_count;
        
        % 更新局部估计
        x_consensus(:, agent) = x_avg - alpha_consensus * (H_avg * x_avg + g_avg);
    end
    
    % 计算误差
    avg_x_consensus = mean(x_consensus, 2);
    consensus_error_history(iter) = norm(avg_x_consensus - x) / norm(x);
    
    % 计算一致性误差
    consensus_err = 0;
    for i = 1:n_agents
        for j = i+1:n_agents
            if adjacency_matrix(i, j) == 1
                consensus_err = consensus_err + norm(x_consensus(:, i) - x_consensus(:, j));
            end
        end
    end
    consensus_consensus_history(iter) = consensus_err;
    
    % 收敛检查
    if iter > max_iter_dist && consensus_consensus_history(iter) < dist_tol && ...
       abs(consensus_error_history(iter) - consensus_error_history(iter-1)) < 1e-8
        fprintf('一致性最小二乘在迭代 %d 收敛\n', iter);
        break;
    end
end

x_consensus_reconstructed = mean(x_consensus, 2) + one_vec;
x_consensus_3d = reshape(x_consensus_reconstructed, [4, n_points]);
consensus_reconstruction_error = vecnorm(x_consensus_3d(1:3,:) - points_3d(1:3,:));

%% 14.4 分布式Levenberg-Marquardt
fprintf('运行分布式Levenberg-Marquardt...\n');
lambda_lm = 0.1;     % LM参数

dlm_error_history = zeros(max_iter_dist, 1);
dlm_consensus_history = zeros(max_iter_dist, 1);

for iter = 1:max_iter_dist
    x_dlm_old = x_dlm;
    
    for agent = 1:n_agents
        A_i = A_cell{agent};
        b_i = b_noisy_cell{agent};
        
        % 计算雅可比矩阵和残差
        residual = A_i * x_dlm(:, agent) - b_i;
        J = A_i;  % 对于线性最小二乘，雅可比就是A_i
        
        % LM更新: (J'J + λI)Δx = -J'r
        H_lm = J' * J + lambda_lm * eye(120);
        g_lm = J' * residual;
        
        delta_x = H_lm \ (-g_lm);
        
        % 与邻居平均增量
        delta_avg = delta_x;
        neighbor_count = 1;
        for neighbor = 1:n_agents
            if adjacency_matrix(agent, neighbor) == 1
                delta_avg = delta_avg + (x_dlm(:, neighbor) - x_dlm(:, agent));
                neighbor_count = neighbor_count + 1;
            end
        end
        delta_avg = delta_avg / neighbor_count;
        
        x_dlm(:, agent) = x_dlm(:, agent) + 0.1 * delta_avg;  % 较小步长
    end
    
    % 计算误差
    avg_x_dlm = mean(x_dlm, 2);
    dlm_error_history(iter) = norm(avg_x_dlm - x) / norm(x);
    
    % 计算一致性误差
    consensus_err = 0;
    for i = 1:n_agents
        for j = i+1:n_agents
            if adjacency_matrix(i, j) == 1
                consensus_err = consensus_err + norm(x_dlm(:, i) - x_dlm(:, j));
            end
        end
    end
    dlm_consensus_history(iter) = consensus_err;
    
    % 收敛检查
    if iter > 30000
        fprintf('分布式LM在迭代 %d 收敛\n', iter);
        break;
    end
end

x_dlm_reconstructed = mean(x_dlm, 2) + one_vec;
x_dlm_3d = reshape(x_dlm_reconstructed, [4, n_points]);
dlm_reconstruction_error = vecnorm(x_dlm_3d(1:3,:) - points_3d(1:3,:));

%% 15. 所有分布式算法结果对比
fprintf('\n=== 所有算法性能对比 ===\n');
fprintf('方法\t\t\t平均误差\t最大误差\t最终相对误差\n');
fprintf('%-20s\t%.6f\t%.6f\t%.6f\n', '原始分布式', mean(reconstruction_error), max(reconstruction_error), error_history(effective_iter));
%fprintf('%-20s\t%.6f\t%.6f\t%.6f\n', '集中式最小二乘', mean(ls_reconstruction_error), max(ls_reconstruction_error), ls_relative_error);
fprintf('%-20s\t%.6f\t%.6f\t%.6f\n', '分布式梯度下降', mean(dgd_reconstruction_error), max(dgd_reconstruction_error), dgd_error_history(iter));
fprintf('%-20s\t%.6f\t%.6f\t%.6f\n', '分布式ADMM', mean(dadmm_reconstruction_error), max(dadmm_reconstruction_error), dadmm_error_history(iter));
fprintf('%-20s\t%.6f\t%.6f\t%.6f\n', '一致性最小二乘', mean(consensus_reconstruction_error), max(consensus_reconstruction_error), consensus_error_history(iter));
fprintf('%-20s\t%.6f\t%.6f\t%.6f\n', '分布式LM', mean(dlm_reconstruction_error), max(dlm_reconstruction_error), dlm_error_history(iter));

%% 16. 收敛曲线对比
figure('Position', [100, 100, 1500, 800]);

% 相对误差收敛
subplot(2, 3, 1);
effective_dgd_iter = min(iter, max_iter_dist);
effective_dadmm_iter = min(iter, max_iter_dist);
effective_consensus_iter = min(iter, max_iter_dist);
effective_dlm_iter = min(iter, max_iter_dist);

plot(1:effective_iter, error_history(1:effective_iter), 'r-', 'LineWidth', 2, 'DisplayName', '原始分布式');
hold on;
plot(1:effective_dgd_iter, dgd_error_history(1:effective_dgd_iter), 'g-', 'LineWidth', 2, 'DisplayName', 'DGD');
plot(1:effective_dadmm_iter, dadmm_error_history(1:effective_dadmm_iter), 'b-', 'LineWidth', 2, 'DisplayName', 'ADMM');
plot(1:effective_consensus_iter, consensus_error_history(1:effective_consensus_iter), 'm-', 'LineWidth', 2, 'DisplayName', '一致性LS');
plot(1:effective_dlm_iter, dlm_error_history(1:effective_dlm_iter), 'c-', 'LineWidth', 2, 'DisplayName', '分布式LM');
%yline(ls_relative_error, 'k--', 'LineWidth', 2, 'DisplayName', '集中式LS');
xlabel('迭代次数');
ylabel('相对误差');
title('分布式算法相对误差收敛对比');
legend('show', 'Location', 'best');
grid on;

% 一致性误差收敛
% subplot(2, 3, 2);
% semilogy(1:effective_iter, consensus_error_history(1:effective_iter), 'r-', 'LineWidth', 2, 'DisplayName', '原始分布式');
% hold on;
% semilogy(1:effective_dgd_iter, dgd_consensus_history(1:effective_dgd_iter), 'g-', 'LineWidth', 2, 'DisplayName', 'DGD');
% semilogy(1:effective_dadmm_iter, dadmm_consensus_history(1:effective_dadmm_iter), 'b-', 'LineWidth', 2, 'DisplayName', 'ADMM');
% %semilogy(1:effective_consensus_iter, consensus_consensus_history(1:effective_consensus_iter), 'm-', 'LineWidth', 2, 'DisplayName', '一致性LS');
% semilogy(1:effective_dlm_iter, dlm_consensus_history(1:effective_dlm_iter), 'c-', 'LineWidth', 2, 'DisplayName', '分布式LM');
% xlabel('迭代次数');
% ylabel('一致性误差（对数尺度）');
% title('分布式算法一致性收敛对比');
% legend('show', 'Location', 'best');
% grid on;

% 3D重构结果对比
subplot(2, 3, 3);
hold on;
scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 100, 'k', 'filled', 'DisplayName', '真实坐标');
scatter3(x_reconstructed_3d(1,:), x_reconstructed_3d(2,:), x_reconstructed_3d(3,:), 80, 'r', 'filled', 'DisplayName', '原始分布式');
scatter3(x_dgd_3d(1,:), x_dgd_3d(2,:), x_dgd_3d(3,:), 60, 'g', 'filled', 'DisplayName', 'DGD');
scatter3(x_dadmm_3d(1,:), x_dadmm_3d(2,:), x_dadmm_3d(3,:), 40, 'b', 'filled', 'DisplayName', 'ADMM');
%scatter3(x_consensus_3d(1,:), x_consensus_3d(2,:), x_consensus_3d(3,:), 30, 'm', 'filled', 'DisplayName', '一致性LS');
xlabel('X'); ylabel('Y'); zlabel('Z');
title('分布式算法3D重构结果');
legend('show', 'Location', 'best');
grid on;
axis equal;

% 误差分布对比
subplot(2, 3, 4);
methods = {'原始分布式', 'DGD', 'ADMM', '一致性LS', '分布式LM'};
avg_errors_all = [mean(reconstruction_error), mean(dgd_reconstruction_error), ...
                  mean(dadmm_reconstruction_error), mean(consensus_reconstruction_error), ...
                  mean(dlm_reconstruction_error)];%, mean(ls_reconstruction_error)];
max_errors_all = [max(reconstruction_error), max(dgd_reconstruction_error), ...
                  max(dadmm_reconstruction_error), max(consensus_reconstruction_error), ...
                  max(dlm_reconstruction_error)];%, max(ls_reconstruction_error)];

bar(1:5, [avg_errors_all; max_errors_all]');
set(gca, 'XTickLabel', methods, 'XTickLabelRotation', 45);
ylabel('误差');
title('所有算法误差对比');
legend('平均误差', '最大误差', 'Location', 'best');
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

