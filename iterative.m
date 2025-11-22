figure;
subplot(1,2,1);
plot(1:effective_iter, error_history(1:effective_iter), 'LineWidth', 2);
xlabel('iterative');
ylabel(['$$\sum{\frac{||v^j-v||}{||v||}}$$'],'Interpreter','latex');
title('relative error');
grid on;

subplot(1,2,2);
semilogy(1:effective_iter, consensus_error_history(1:effective_iter), 'LineWidth', 2);
xlabel('iterative');
ylabel('$$\sum_{j,k\in N}{||v^j-v^k||}$$','Interpreter','latex');
title('consistency error');
grid on;