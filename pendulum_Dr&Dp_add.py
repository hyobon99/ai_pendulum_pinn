import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ------------------------------------------------------------------------------
# 1. 설정
# ------------------------------------------------------------------------------
DTYPE = torch.float64
torch.set_default_dtype(DTYPE)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# [알려진 물리 상수]
Rm, kt, km = 8.4, 0.042, 0.042
Mr, Lr = 0.095, 0.085
Mp, Lp = 0.024, 0.129
g = 9.81

l_p, l_r = Lp / 2.0, Lr

# ------------------------------------------------------------------------------
# 2. PINN 모델
# ------------------------------------------------------------------------------
class PendulumPINN(nn.Module):
    def __init__(self, t_min, t_max):
        super().__init__()
        
        self.t_min = t_min
        self.t_max = t_max
        self.t_scale = t_max - t_min 

        self.net = nn.Sequential(
            nn.Linear(1, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 2)
        )
        
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        # 파라미터 정의
        self.Jr_param = nn.Parameter(torch.tensor([-1.0], dtype=DTYPE)) 
        self.Jp_param = nn.Parameter(torch.tensor([-2.0], dtype=DTYPE))
        self.inertia_scale = 1e-4

        self.Dr_param = nn.Parameter(torch.tensor([-1.0], dtype=DTYPE))
        self.Dp_param = nn.Parameter(torch.tensor([-1.0], dtype=DTYPE))
        self.damping_scale = 1e-3 

    def forward(self, t_norm):
        return self.net(t_norm)

    def get_parameters(self):
        Jr = torch.nn.functional.softplus(self.Jr_param) * self.inertia_scale
        Jp = torch.nn.functional.softplus(self.Jp_param) * self.inertia_scale
        Dr = torch.nn.functional.softplus(self.Dr_param) * self.damping_scale
        Dp = torch.nn.functional.softplus(self.Dp_param) * self.damping_scale
        return Jr, Jp, Dr, Dp

    # [내부 계산용 공통 함수] 미분 및 물리 수식 계산
    def _compute_physics(self, t_norm, u_input):
        t_norm = t_norm.requires_grad_(True)
        outputs = self.forward(t_norm)
        
        theta = outputs[:, 0:1]
        alpha = outputs[:, 1:2]
        
        # 1차 미분
        d_theta_d_tn = torch.autograd.grad(theta, t_norm, torch.ones_like(theta), create_graph=True)[0]
        d_alpha_d_tn = torch.autograd.grad(alpha, t_norm, torch.ones_like(alpha), create_graph=True)[0]
        
        theta_dot = d_theta_d_tn / self.t_scale
        alpha_dot = d_alpha_d_tn / self.t_scale
        
        # 2차 미분
        d_theta_dd_tn = torch.autograd.grad(d_theta_d_tn, t_norm, torch.ones_like(d_theta_d_tn), create_graph=True)[0]
        d_alpha_dd_tn = torch.autograd.grad(d_alpha_d_tn, t_norm, torch.ones_like(d_alpha_d_tn), create_graph=True)[0]
        
        theta_ddot = d_theta_dd_tn / (self.t_scale ** 2)
        alpha_ddot = d_alpha_dd_tn / (self.t_scale ** 2)
        
        Jr, Jp, Dr, Dp = self.get_parameters()
        
        M_arm_eff = Jr + Mp * (Lr**2)
        M_pen_eff = Jp + Mp * (l_p**2)
        M_coup    = Mp * l_p * Lr
        
        M11 = M_arm_eff
        M12 = -M_coup * torch.cos(alpha)
        M22 = M_pen_eff
        
        tau = (kt / Rm) * (u_input - km * theta_dot)
        coriolis = M_coup * torch.sin(alpha) * (alpha_dot**2)
        gravity = -Mp * g * l_p * torch.sin(alpha) 
        
        lhs_1 = M11 * theta_ddot + M12 * alpha_ddot
        rhs_1 = tau - Dr * theta_dot + coriolis
        res_1 = lhs_1 - rhs_1
        
        lhs_2 = M12 * theta_ddot + M22 * alpha_ddot
        rhs_2 = -Dp * alpha_dot + gravity
        res_2 = lhs_2 - rhs_2
        
        return res_1, res_2

    def get_physics_loss(self, t_norm, u_input):
        res_1, res_2 = self._compute_physics(t_norm, u_input)
        
        # NaN 방지용 안전장치
        res_1 = torch.clamp(res_1, -1e3, 1e3)
        res_2 = torch.clamp(res_2, -1e3, 1e3)

        loss_phys = torch.mean(res_1**2) + torch.mean(res_2**2)
        return loss_phys

    # [추가] 그래프 그리기용 잔차 반환 함수 (No Grad)
    def get_residuals(self, t_norm, u_input):
        res_1, res_2 = self._compute_physics(t_norm, u_input)
        return res_1.detach(), res_2.detach()

# ------------------------------------------------------------------------------
# 3. 데이터 및 메인 루프
# ------------------------------------------------------------------------------
def load_data(file_path):
    df = pd.read_csv(file_path)
    t_raw = df['time_t'].values
    theta_raw = df['servo_arm_theta'].values
    alpha_raw = df['pendulum_alpha'].values
    u_raw = df['input_V'].values

    t_min = t_raw.min()
    t_max = t_raw.max()
    
    t_norm = (t_raw - t_min) / (t_max - t_min)
    
    t_tensor = torch.tensor(t_norm.reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    x_tensor = torch.tensor(np.stack([theta_raw, alpha_raw], axis=1), dtype=DTYPE, device=DEVICE)
    u_tensor = torch.tensor(u_raw.reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    
    return t_tensor, x_tensor, u_tensor, t_min, t_max

def main():
    # 파일 경로 확인
    file_path = './1115/time_0.003(1)_with_headers_matlab.csv'
    
    # 결과 저장용 폴더 생성
    save_dir = './results'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    try:
        t_data_norm, x_data, u_data, t_min, t_max = load_data(file_path)
        print(f"데이터 로드 완료. 시간: {t_min:.2f}s ~ {t_max:.2f}s")
    except Exception as e:
        print(f"CSV 파일 로드 실패: {e}")
        return

    pinn = PendulumPINN(t_min, t_max).to(DEVICE)
    optimizer = torch.optim.Adam(pinn.parameters(), lr=1e-3)
    
    epochs = 10000
    print("학습 시작 (Inverse Dynamics w/ Damping Identification)...")
    
    # [수정] Loss 저장을 위한 리스트 초기화
    hist_total = []
    hist_data = []
    hist_phys = []
    
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        
        # 1. Data Loss
        x_pred = pinn(t_data_norm)
        loss_data = torch.mean((x_pred - x_data)**2)
        
        # 2. Physics Loss
        if epoch < 2000:
            loss_physics = torch.tensor(0.0, device=DEVICE)
            lambda_phys = 0.0
        else:
            loss_physics = pinn.get_physics_loss(t_data_norm, u_data)
            if torch.isnan(loss_physics):
                loss_physics = torch.tensor(0.0, device=DEVICE)
                lambda_phys = 0.0
            else:
                lambda_phys = 0.3 * min(1.0, (epoch - 2000) / 2000.0)
        
        total_loss = loss_data + lambda_phys * loss_physics
        total_loss.backward()
        
        torch.nn.utils.clip_grad_norm_(pinn.parameters(), max_norm=1.0)
        optimizer.step()
        
        # [수정] 매 Epoch마다 Loss 기록
        hist_total.append(total_loss.item())
        hist_data.append(loss_data.item())
        hist_phys.append(loss_physics.item() if isinstance(loss_physics, torch.Tensor) else loss_physics)

        if epoch % 500 == 0:
            Jr, Jp, Dr, Dp = pinn.get_parameters()
            print(f"Epoch {epoch:5d} | Total: {total_loss.item():.6f} (Data: {loss_data.item():.6f}, Phys: {loss_physics.item():.6f})")

    # 최종 파라미터 출력
    Jr_final, Jp_final, Dr_final, Dp_final = pinn.get_parameters()
    print("=" * 50)
    print(f"최종 식별된 파라미터:")
    print(f"Jr: {Jr_final.item():.6e}, Jp: {Jp_final.item():.6e}")
    print(f"Dr: {Dr_final.item():.6e}, Dp: {Dp_final.item():.6e}")
    print("=" * 50)

    # --------------------------------------------------------------------------
    # 4. 결과 저장 1: Loss History Plot
    # --------------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    plt.semilogy(hist_total, label='Total Loss', linewidth=2, alpha=0.8)
    plt.semilogy(hist_data, label='Data Loss', linewidth=1.5, linestyle='--', alpha=0.7)
    plt.semilogy(hist_phys, label='Physics Loss', linewidth=1.5, linestyle=':', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Log Scale)')
    plt.title('Training Loss History')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    loss_path = os.path.join(save_dir, 'training_loss_history.png')
    plt.savefig(loss_path, dpi=300)
    print(f"Loss 그래프 저장 완료: {loss_path}")
    plt.show() # 필요시 주석 처리

    # --------------------------------------------------------------------------
    # 5. 결과 저장 2: Comparison & Residual Plot (4분할)
    # --------------------------------------------------------------------------
    with torch.no_grad():
        pred_x = pinn(t_data_norm).cpu().numpy()
        true_x = x_data.cpu().numpy()
        t_plot = t_data_norm.cpu().numpy().flatten() * (t_max - t_min) + t_min
        
        # 잔차 계산 (그래프용)
        res1_tensor, res2_tensor = pinn.get_residuals(t_data_norm, u_data)
        res1 = res1_tensor.cpu().numpy().flatten()
        res2 = res2_tensor.cpu().numpy().flatten()

    # 2x2 서브플롯 생성
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # (1) Rotary Arm Theta
    axes[0, 0].plot(t_plot, true_x[:, 0], 'k.', label='Ground Truth', markersize=2, alpha=0.3)
    axes[0, 0].plot(t_plot, pred_x[:, 0], 'r-', label='PINN Prediction', linewidth=1.5)
    axes[0, 0].set_title(f'Rotary Arm (Dr={Dr_final.item():.2e})')
    axes[0, 0].set_ylabel('Theta (rad)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # (2) Pendulum Alpha
    axes[0, 1].plot(t_plot, true_x[:, 1], 'k.', label='Ground Truth', markersize=2, alpha=0.3)
    axes[0, 1].plot(t_plot, pred_x[:, 1], 'b-', label='PINN Prediction', linewidth=1.5)
    axes[0, 1].set_title(f'Pendulum (Dp={Dp_final.item():.2e})')
    axes[0, 1].set_ylabel('Alpha (rad)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # (3) Residual 1 (Arm Dynamics)
    axes[1, 0].plot(t_plot, res1, 'g-', linewidth=1.2)
    axes[1, 0].set_title('Physics Residual 1 (Rotary Arm Dynamics)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Residual (LHS - RHS)')
    axes[1, 0].grid(True, alpha=0.3)

    # (4) Residual 2 (Pendulum Dynamics)
    axes[1, 1].plot(t_plot, res2, 'm-', linewidth=1.2)
    axes[1, 1].set_title('Physics Residual 2 (Pendulum Dynamics)')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Residual (LHS - RHS)')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    result_path = os.path.join(save_dir, 'simulation_result_with_residuals.png')
    plt.savefig(result_path, dpi=300)
    print(f"결과 그래프 저장 완료: {result_path}")
    plt.show()

if __name__ == "__main__":
    main()