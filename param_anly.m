clear; clc; close all;

%% 参数
n_agents = 5;       % 智能体数量
n_points = 30;      % 物体数量
dim_3d = 4;         % 三维齐次坐标维度
dim_2d_homo = 3;    % 二维齐次坐标维度（u,v,1）
nnnn=[1,2,4,8,16,32,48,64,80,96,128,150,172,214,256,320,384,512,768,1024];
%% 生成30个三维点的齐次坐标
points_3d = [rand(3, n_points) * 2 - 1; ones(1, n_points)]; % 4×30，齐次坐标
points_3d_homo = points_3d;

% 将坐标向量化 (120×1)
x_true_vec = points_3d_homo(:);             % 真实的齐次坐标向量
one_vec = ones(120, 1);
x = x_true_vec - one_vec;                   % 论文中的x


xxx_list=zeros(100,20);

%% 构建通信拓扑和拉普拉斯矩阵
adjacency_matrix = zeros(n_agents);
for i = 1:n_agents
    if i == 1
        adjacency_matrix(i, n_agents) = 1;
        adjacency_matrix(i, i+1) = 1;
    elseif i == n_agents
        adjacency_matrix(i, i-1) = 1;
        adjacency_matrix(i, 1) = 1;
    else
        adjacency_matrix(i, i-1) = 1;
        adjacency_matrix(i, i+1) = 1;
    end
end

degree_matrix = diag(sum(adjacency_matrix, 2));
L = degree_matrix - adjacency_matrix;        % 拉普拉斯矩阵
L_kron = kron(L, eye(120));         % Kronecker积扩展

%% 3. 生成每个智能体的相机投影矩阵和观测矩阵
A_cell = cell(1, n_agents);
P_cell = cell(1, n_agents);

for agent = 1:n_agents
    % 生成3×4的相机投影矩阵（齐次坐标投影）
    % 设置相机位置为环形围绕原点
    theta = (agent-0.5) * 2*pi/n_agents;
    camera_pos = [3*sin(theta); 3*cos(theta); 4];  % 相机位置
    
    % 计算相机朝向原点的旋转矩阵
    % 相机Z轴指向原点
    z_axis = -camera_pos / norm(camera_pos);
    
    % 计算相机的X轴（假设Y轴大致向上）
    up_vector = [0; 0; 1];  % 世界坐标系的上方向
    x_axis = cross(up_vector, z_axis);
    x_axis = x_axis / norm(x_axis);
    
    % 计算相机的Y轴
    y_axis = cross(z_axis, x_axis);
    y_axis = y_axis / norm(y_axis);
    
    % 构建旋转矩阵 [X, Y, Z]
    R = [x_axis, y_axis, z_axis]';
    
    % 平移向量（相机位置）
    t = -R * camera_pos;
    
    % 构建投影矩阵 P = K * [R|t]，其中K是内参矩阵
    fx = 1; fy = 1; cx = 0.5; cy = 0.5;
    K = [fx, 0, cx;
         0, fy, cy;
         0, 0, 1];
    
    P = K * [R, t];
    P_cell{agent} = P;
    
    % 构建观测矩阵A_i (90×120) - 块对角矩阵
    % 每个点对应一个3×4的投影块
    A_i = zeros(n_points * dim_2d_homo, n_points * dim_3d);
    for i = 1:n_points
        row_start = (i-1)*dim_2d_homo + 1;
        row_end = i*dim_2d_homo;
        col_start = (i-1)*dim_3d + 1;
        col_end = i*dim_3d;
        A_i(row_start:row_end, col_start:col_end) = P;
    end
    A_cell{agent} = A_i;
    
    fprintf('智能体 %d: 相机位置 (%.2f, %.2f, %.2f)\n', ...
            agent, camera_pos(1), camera_pos(2), camera_pos(3));
    fprintf('智能体 %d: 投影矩阵P大小为 %dx%d, 观测矩阵A大小为 %dx%d\n', ...
            agent, size(P,1), size(P,2), size(A_i,1), size(A_i,2));
end

%% 显示相机位置和朝向
figure;
hold on;

% 绘制三维点云
scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 50, 'filled', 'b');
text(points_3d(1,:), points_3d(2,:), points_3d(3,:), num2str((1:n_points)'), 'FontSize', 8);

% 绘制相机位置和朝向
colors = lines(n_agents);
for agent = 1:n_agents
    theta = (agent-0.5) * 2*pi/n_agents;
    camera_pos = [3*sin(theta); 3*cos(theta); 5];
    
    % 绘制相机位置
    scatter3(camera_pos(1), camera_pos(2), camera_pos(3), 100, 's', ...
             'MarkerFaceColor', colors(agent,:), 'MarkerEdgeColor', 'k');
    
    % 绘制从相机指向原点的向量
    quiver3(camera_pos(1), camera_pos(2), camera_pos(3), ...
            -camera_pos(1), -camera_pos(2), -camera_pos(3), ...
            0.5, 'Color', colors(agent,:), 'LineWidth', 2, 'MaxHeadSize', 0.5);
    
    text(camera_pos(1), camera_pos(2), camera_pos(3), ...
         sprintf('Cam%d', agent), 'FontSize', 10, 'FontWeight', 'bold');
end

% 绘制坐标轴
quiver3(0,0,0,1,0,0,1,'r','LineWidth',2,'MaxHeadSize',0.3); text(1.2,0,0,'X','Color','r','FontSize',12);
quiver3(0,0,0,0,1,0,1,'g','LineWidth',2,'MaxHeadSize',0.3); text(0,1.2,0,'Y','Color','g','FontSize',12);
quiver3(0,0,0,0,0,1,1,'b','LineWidth',2,'MaxHeadSize',0.3); text(0,0,1.2,'Z','Color','b','FontSize',12);

title('Camera position and orientation configuration');
xlabel('X'); ylabel('Y'); zlabel('Z');
grid on;
axis equal;
view(3);

%% 生成观测数据并添加噪声
b_true_cell = cell(1, n_agents);
b_noisy_cell = cell(1, n_agents);
noise_level = [0.01,0.01,0.3,0.01,0.01];  % 噪声水平
k=1;
for error_n2=0.2:0.05:0.5
    noise_level(3,1)=error_n2;
fprintf('生成观测数据...\n');
for agent = 1:n_agents
    A_i = A_cell{agent};
    
    % 正确的b计算方式: b_true = A_i * x
    b_true = A_i * x;
    b_true_cell{agent} = b_true;
    
    % 添加高斯噪声
    noise = noise_level(agent) * randn(size(b_true));
    b_noisy = b_true + noise;
    b_noisy_cell{agent} = b_noisy;
    
    % 验证齐次坐标
    homo_coords = b_noisy + A_i * one_vec; % 还原到实际齐次坐标
    % 转换为像素坐标（除以第三维）
    pixel_coords = zeros(2, n_points);
    for i = 1:n_points
        idx = (i-1)*3 + 1;
        homo = homo_coords(idx:idx+2);
        if abs(homo(3)) > 1e-6
            pixel_coords(:, i) = homo(1:2) / homo(3);
        else
            pixel_coords(:, i) = homo(1:2);
        end
    end
    
    fprintf('智能体 %d: 像素坐标范围 [%.3f, %.3f] x [%.3f, %.3f]\n', ...
            agent, min(pixel_coords(1,:)), max(pixel_coords(1,:)), ...
            min(pixel_coords(2,:)), max(pixel_coords(2,:)));
end

%% 绘制观测数据（像素坐标）
figure('Position', [100, 100, 1200, 800]);
for agent = 1:n_agents
    subplot(2, 3, agent+1);
    A_i = A_cell{agent};
    b_true_agent = b_true_cell{agent};
    b_noisy_agent = b_noisy_cell{agent};
    
    % 还原到实际齐次坐标并转换为像素坐标
    homo_coords_true = b_true_agent + A_i * one_vec;
    homo_coords_noisy = b_noisy_agent + A_i * one_vec;
    
    % 转换为像素坐标
    pixel_true = zeros(2, n_points);
    pixel_noisy = zeros(2, n_points);
    for i = 1:n_points
        idx = (i-1)*3 + 1;
        % 真实坐标
        homo_true = homo_coords_true(idx:idx+2);
        if abs(homo_true(3)) > 1e-6
            pixel_true(:, i) = homo_true(1:2) / homo_true(3);
        end
        % 噪声坐标
        homo_noisy = homo_coords_noisy(idx:idx+2);
        if abs(homo_noisy(3)) > 1e-6
            pixel_noisy(:, i) = homo_noisy(1:2) / homo_noisy(3);
        end
    end
    
    plot(pixel_true(1,:), pixel_true(2,:), 'bo', 'MarkerSize', 8, 'LineWidth', 2);
    hold on;
    plot(pixel_noisy(1,:), pixel_noisy(2,:), 'rx', 'MarkerSize', 6, 'LineWidth', 1.5);
    title(sprintf('智能体 %d 的观测(像素坐标)', agent));
    xlabel('u像素坐标'); ylabel('v像素坐标');
    legend('真实观测', '含噪声观测');
    grid on;
    axis equal;
end
subplot(2, 3, 1);
scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 50, 'filled', 'b');
text(points_3d(1,:), points_3d(2,:), points_3d(3,:), num2str((1:n_points)'), 'FontSize', 8);
title('物体的三维坐标');
xlabel('u像素坐标'); ylabel('v像素坐标');
legend('真实观测', '含噪声观测');
grid on;

%% 分布式平滑神经动力学方法实现
fprintf('\n开始分布式优化...\n');

% 算法参数
dt = 0.0001;        % 更小的步长
max_iter = 160000;   % 更多迭代次数
u0 = 0.05;          % 平滑参数
p = 1.2;            % Lp范数的p值

%epsilon = 30*noise_level;     % 约束容忍度
for iiii=1:20
    epsilon = nnnn(1,iiii)*noise_level;
% 初始化变量
x_est = zeros(120, n_agents);        % 每个智能体的状态估计
lambda_est = zeros(n_agents, 1);     % 拉格朗日乘子
eta_est = zeros(120, n_agents);      % 辅助变量

% 存储收敛过程
error_history = zeros(max_iter, 1);
consensus_error_history = zeros(max_iter, 1);

% 主循环
for iter = 1:max_iter
    % 更新平滑参数
    u = u0 * exp(-0.0005 * iter);
    
    % 对每个智能体进行更新
    for agent = 1:n_agents
        A_i = A_cell{agent};
        b_i = b_noisy_cell{agent};
        
        % 计算梯度项
        grad_F = compute_grad_F(x_est(:, agent), u);
        grad_G = compute_grad_G(A_i, x_est(:, agent), b_i, u, p);
        
        % 计算约束违反项
        G_val = compute_G(A_i, x_est(:, agent), b_i, u, p, epsilon(agent));
        
        % 计算邻居通信项
        comm_term_x = zeros(120, 1);
        comm_term_eta = zeros(120, 1);
        for neighbor = 1:n_agents
            if adjacency_matrix(agent, neighbor) == 1
                comm_term_x = comm_term_x + (x_est(:, agent) - x_est(:, neighbor));
                comm_term_eta = comm_term_eta + (eta_est(:, agent) - eta_est(:, neighbor));
            end
        end
        
        % 更新方程 (论文中的公式12)
        lambda_plus = max(0, lambda_est(agent) + G_val);
        
        dx = -2 * (grad_F + grad_G * lambda_plus) - comm_term_x - comm_term_eta;
        dlambda = -lambda_est(agent) + lambda_plus;
        deta = x_est(:, agent);
        
        x_est(:, agent) = x_est(:, agent) + dt * dx;
        lambda_est(agent) = lambda_est(agent) + dt * dlambda;
        eta_est(:, agent) = eta_est(:, agent) + dt * deta;
    end
    
    % 计算平均误差和一致性误差
    avg_x_est = mean(x_est, 2);
    error_history(iter) = norm(avg_x_est - x) / norm(x);
    
    % 计算一致性误差
    consensus_error = 0;
    for i = 1:n_agents
        for j = i+1:n_agents
            if adjacency_matrix(i, j) == 1
                consensus_error = consensus_error + norm(x_est(:, i) - x_est(:, j));
            end
        end
    end
    consensus_error_history(iter) = consensus_error;
    
    % 显示进度
    if mod(iter, 1000) == 0
        fprintf('迭代 %d/%d, 相对误差: %.6f, 一致性误差: %.6f\n', ...
                iter, max_iter, error_history(iter), consensus_error_history(iter));
    end
    
    % 收敛检查
    if iter > 2000 && error_history(iter) < 5e-3 && consensus_error_history(iter) < 1e-4
        fprintf('在迭代 %d 收敛\n', iter);
        break;
    end
end

xxx_list(iiii,k)=error_history(iter);
end
% figure(20)
% plot(nnnn,xxx_list(1:20,k),'LineWidth',2),hold on
k=k+1;
end
effective_iter = min(iter, max_iter);
figure(20)
semilogx(nnnn,xxx_list(1:20,1:7),'LineWidth',2),hold on;
legend("a_{mp}^3=0.2","a_{mp}^3=0.25","a_{mp}^3=0.3","a_{mp}^3=0.35","a_{mp}^3=0.4","a_{mp}^3=0.45","a_{mp}^3=0.5");
ylabel(['$$\sum{\frac{||v^j-v_o||}{||v_o||}}$$'],'Interpreter','latex');
xlabel(['$$n$$'],'Interpreter','latex');
%% 结果可视化
% 计算最终的重构结果
x_reconstructed = mean(x_est, 2) + one_vec;
x_reconstructed_3d = reshape(x_reconstructed, [4, 30]);

% 绘制收敛曲线
figure;
subplot(1,2,1);
plot(1:effective_iter, error_history(1:effective_iter), 'LineWidth', 2);
xlabel('迭代次数');
ylabel('相对误差');
title('重构误差收敛曲线');
grid on;

subplot(1,2,2);
semilogy(1:effective_iter, consensus_error_history(1:effective_iter), 'LineWidth', 2);
xlabel('迭代次数');
ylabel('一致性误差');
title('一致性误差收敛曲线');
grid on;

% 绘制原始点云和重构点云
figure('Position', [100, 100, 1500, 500]);

% 原始三维点云
subplot(1, 2, 1);
scatter3(points_3d(1,:), points_3d(2,:), points_3d(3,:), 50, "red",'filled'),hold on;
xlabel('X'); ylabel('Y'); zlabel('Z');
grid on;

% 重构三维点云
subplot(1, 2, 1);
scatter3(x_reconstructed_3d(1,:), x_reconstructed_3d(2,:), x_reconstructed_3d(3,:), 50, "cyan",'filled');
title('重构三维点云');
legend('真实坐标', '重构的坐标');
xlabel('X'); ylabel('Y'); zlabel('Z');
grid on;

% 重构误差
subplot(1, 2, 2);
reconstruction_error = vecnorm(x_reconstructed_3d(1:3,:) - points_3d(1:3,:));
bar(reconstruction_error);
title('每个点的重构误差');
xlabel('点索引');
ylabel('欧氏距离误差');
grid on;

% 显示统计结果
fprintf('\n=== 重构结果统计 ===\n');
fprintf('平均重构误差: %.6f\n', mean(reconstruction_error));
fprintf('最大重构误差: %.6f\n', max(reconstruction_error));
fprintf('最终相对误差: %.6f\n', error_history(effective_iter));
fprintf('最终一致性误差: %.6f\n', consensus_error_history(effective_iter));

% 验证重构的观测数据
fprintf('\n=== 观测数据验证 ===\n');
for agent = 1:n_agents
    A_i = A_cell{agent};
    b_reconstructed = A_i * (x_reconstructed - one_vec);
    b_original = b_true_cell{agent};
    obs_error = norm(b_reconstructed - b_original) / norm(b_original);
    fprintf('智能体 %d 观测重构误差: %.6f\n', agent, obs_error);
end

%% 辅助函数定义
function grad = compute_grad_F(x, u)
    % 计算平滑L1范数的梯度
    grad = zeros(size(x));
    for i = 1:length(x)
        if abs(x(i)) > u
            grad(i) = sign(x(i));
        else
            grad(i) = x(i) / u;
        end
    end
    grad = grad / length(x);  % 论文中的1/w因子
end

function grad = compute_grad_G(A, x, b, u, p)
    % 计算约束函数的梯度
    residual = A * x - b;
    grad = zeros(size(x));
    
    for i = 1:length(residual)
        abs_res = abs(residual(i));
        if abs_res > u
            grad = grad + p * abs_res^(p-1) * sign(residual(i)) * A(i,:)';
        else
            temp_val = (residual(i)^2/(2*u) + u/2);
            if temp_val > 0
                grad = grad + p * temp_val^(p-1) * (residual(i)/u) * A(i,:)';
            end
        end
    end
end

function G_val = compute_G(A, x, b, u, p, epsilon)
    % 计算约束函数值
    residual = A * x - b;
    G_sum = 0;
    
    for i = 1:length(residual)
        abs_res = abs(residual(i));
        if abs_res > u
            G_sum = G_sum + abs_res^p;
        else
            temp_val = (residual(i)^2/(2*u) + u/2);
            G_sum = G_sum + temp_val^p;
        end
    end
    
    G_val = G_sum - epsilon;
end