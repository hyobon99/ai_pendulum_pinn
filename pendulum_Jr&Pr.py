import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt

# ------------------------------------------------------------------------------
# 1. 설정
# ------------------------------------------------------------------------------
DTYPE = torch.float64
torch.set_default_dtype(DTYPE)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# 물리 상수 (MATLAB 코드 기준 및 제공된 값)
Rm, kt, km = 8.4, 0.042, 0.042
Mr, Lr = 0.095, 0.085
Mp, Lp = 0.024, 0.129
g = 9.81
# 감쇠 계수 (발산 방지를 위해 최소한의 값 설정, 필요시 학습 가능 파라미터로 변경 가능)
Dr, Dp = 0.0005, 0.0005 
l_p, l_r = Lp / 2.0, Lr

# ------------------------------------------------------------------------------
# 2. PINN 모델 (Inverse Dynamics + Time Normalization)
# ------------------------------------------------------------------------------
class PendulumPINN(nn.Module):
    def __init__(self, t_min, t_max):
        super().__init__()
        
        self.t_min = t_min
        self.t_max = t_max
        # 시간 정규화 스케일: 정규화된 시간 t_norm을 실제 시간으로 미분할 때 필요
        self.t_scale = t_max - t_min 

        # 활성화 함수로 Tanh 사용 (2차 미분까지 부드럽게 이어짐)
        self.net = nn.Sequential(
            nn.Linear(1, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 2) # 출력: theta (arm), alpha (pendulum)
        )
        
        # 가중치 초기화 (Xavier Normal)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        # [학습할 물리 파라미터]
        # 초기값을 로그 스케일이나 음수에서 시작하여 softplus로 양수 변환
        # MATLAB 기준 Jp ~ 3.3e-5, Jr ~ 5.7e-5
        # 학습 안정성을 위해 내부 파라미터는 1 근처에서 놀도록 하고 scale을 곱함
        self.Jr_param = nn.Parameter(torch.tensor([-1.0], dtype=DTYPE)) 
        self.Jp_param = nn.Parameter(torch.tensor([-2.0], dtype=DTYPE))
        self.param_scale = 1e-4 # 파라미터 스케일 팩터

    def forward(self, t_norm):
        # 신경망 입력: 정규화된 시간 (0.0 ~ 1.0)
        return self.net(t_norm)

    def get_parameters(self):
        # 항상 양수(Positive)가 되도록 Softplus 사용
        Jr = torch.nn.functional.softplus(self.Jr_param) * self.param_scale
        Jp = torch.nn.functional.softplus(self.Jp_param) * self.param_scale
        return Jr, Jp

    def get_physics_loss(self, t_norm, u_input):
        """
        [수정된 Inverse Dynamics Residual Method]
        """
        t_norm.requires_grad = True
        outputs = self.forward(t_norm)
        
        # 출력을 먼저 분리합니다.
        theta = outputs[:, 0:1]
        alpha = outputs[:, 1:2]
        
        # --- [핵심 수정] 각각에 대해 미분 수행 ---
        # ones_like(theta)는 스칼라 1.0을 의미하므로, 이는 d(theta)/dt_norm을 정확히 계산합니다.
        
        # 1차 미분 (Velocity)
        d_theta_d_tn = torch.autograd.grad(theta, t_norm, torch.ones_like(theta), create_graph=True)[0]
        d_alpha_d_tn = torch.autograd.grad(alpha, t_norm, torch.ones_like(alpha), create_graph=True)[0]
        
        theta_dot = d_theta_d_tn / self.t_scale
        alpha_dot = d_alpha_d_tn / self.t_scale
        
        # 2차 미분 (Acceleration)
        d_theta_dd_tn = torch.autograd.grad(d_theta_d_tn, t_norm, torch.ones_like(d_theta_d_tn), create_graph=True)[0]
        d_alpha_dd_tn = torch.autograd.grad(d_alpha_d_tn, t_norm, torch.ones_like(d_alpha_d_tn), create_graph=True)[0]
        
        theta_ddot = d_theta_dd_tn / (self.t_scale ** 2)
        alpha_ddot = d_alpha_dd_tn / (self.t_scale ** 2)
        
        # 파라미터 로드
        Jr, Jp = self.get_parameters()
        
        # --- 물리 행렬 구성 (Mass Matrix) ---
        # M_arm_eff = Jr + Mp * Lr^2 (MATLAB 코드와 매칭)
        M_arm_eff = Jr + Mp * (Lr**2)
        M_pen_eff = Jp + Mp * (l_p**2)
        M_coup    = Mp * l_p * Lr
        
        M11 = M_arm_eff
        M12 = -M_coup * torch.cos(alpha)
        # M21 = M12
        M22 = M_pen_eff
        
        # --- Dynamics Terms ---
        # 모터 토크
        tau = (kt / Rm) * (u_input - km * theta_dot)
        
        # Coriolis & Gravity
        coriolis = M_coup * torch.sin(alpha) * (alpha_dot**2)
        gravity = -Mp * g * l_p * torch.sin(alpha) 
        
        # --- Residual Calculation ---
        # Eq 1: Rotary Arm
        lhs_1 = M11 * theta_ddot + M12 * alpha_ddot
        rhs_1 = tau - Dr * theta_dot + coriolis
        res_1 = lhs_1 - rhs_1
        
        # Eq 2: Pendulum
        lhs_2 = M12 * theta_ddot + M22 * alpha_ddot
        rhs_2 = -Dp * alpha_dot + gravity
        res_2 = lhs_2 - rhs_2
        
        # [추가 팁] NaN 방지를 위한 안전장치
        # Clamp는 NaN이 발생한 후에는 소용이 없으므로, 로스 계산 전 값의 유효성을 체크하거나
        # 학습 초기 매우 큰 가속도에 의한 NaN을 막기 위해 residual 자체를 tanh 등으로 soft-clip 할 수도 있습니다.
        # 여기서는 기존 clamp를 유지하되, 범위를 조금 더 좁혀 초기 안정성을 확보합니다.
        
        res_1 = torch.clamp(res_1, -1e3, 1e3)
        res_2 = torch.clamp(res_2, -1e3, 1e3)

        loss_phys = torch.mean(res_1**2) + torch.mean(res_2**2)
        return loss_phys

# ------------------------------------------------------------------------------
# 3. 데이터 및 메인 루프
# ------------------------------------------------------------------------------
def load_data(file_path):
    df = pd.read_csv(file_path)
    
    # 데이터 추출
    t_raw = df['time_t'].values
    theta_raw = df['servo_arm_theta'].values
    alpha_raw = df['pendulum_alpha'].values
    u_raw = df['input_V'].values

    # 시간 정규화를 위한 min/max 계산
    t_min = t_raw.min()
    t_max = t_raw.max()
    
    # [중요] 신경망 입력을 위해 시간 t를 0.0 ~ 1.0 범위로 정규화
    t_norm = (t_raw - t_min) / (t_max - t_min)
    
    # Tensor 변환
    t_tensor = torch.tensor(t_norm.reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    x_tensor = torch.tensor(np.stack([theta_raw, alpha_raw], axis=1), dtype=DTYPE, device=DEVICE)
    u_tensor = torch.tensor(u_raw.reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    
    return t_tensor, x_tensor, u_tensor, t_min, t_max

def main():
    file_path = 'time_0.03_with_headers_matlab.csv'
    try:
        t_data_norm, x_data, u_data, t_min, t_max = load_data(file_path)
        print(f"데이터 로드 완료. 시간: {t_min:.2f}s ~ {t_max:.2f}s")
    except Exception as e:
        print(f"CSV 파일 로드 실패: {e}")
        return

    # 모델 초기화 (정규화된 시간 범위 고려를 위해 t_min, t_max는 내부 계산용으로 활용 안함, scale만 중요)
    pinn = PendulumPINN(t_min, t_max).to(DEVICE)
    optimizer = torch.optim.Adam(pinn.parameters(), lr=1e-3, weight_decay=1e-6)
    
    # 학습 설정
    epochs = 10000
    print("학습 시작 (Inverse Dynamics Mode)...")
    
    history_loss = []
    
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        
        # 1. Data Fitting Loss (지도 학습)
        x_pred = pinn(t_data_norm)
        loss_data = torch.mean((x_pred - x_data)**2)
        
        # 2. Physics Loss (Warm-up Schedule)
        # 초반 2000 에폭은 데이터 피팅만 수행하여 미분값(가속도)을 안정화
        if epoch < 2000:
            loss_physics = torch.tensor(0.0, device=DEVICE)
            lambda_phys = 0.0
        else:
            loss_physics = pinn.get_physics_loss(t_data_norm, u_data)
            
            # 만약 여전히 NaN이 뜨면 해당 스텝은 물리 로스 무시
            if torch.isnan(loss_physics):
                print(f"[Warning] Epoch {epoch}: Physics Loss is NaN. Skipping physics update.")
                loss_physics = torch.tensor(0.0, device=DEVICE)
                lambda_phys = 0.0
            else:
                # 물리 로스 가중치를 서서히 증가 (Curriculum Learning)
                lambda_phys = 1e-5 * min(1.0, (epoch - 2000) / 1000.0)
        
        total_loss = loss_data + lambda_phys * loss_physics
        
        total_loss.backward()
        
        # Gradient Clipping (기울기 폭주 방지 - 필수)
        torch.nn.utils.clip_grad_norm_(pinn.parameters(), max_norm=0.5)
        
        optimizer.step()
        
        # 로그 출력
        if epoch % 500 == 0:
            Jr, Jp = pinn.get_parameters()
            print(f"Epoch {epoch:5d} | Total: {total_loss.item():.6f} "
                  f"(Data: {loss_data.item():.6f}, Phys: {loss_physics.item():.6f}) | "
                  f"Jr: {Jr.item():.4e}, Jp: {Jp.item():.4e}")
            history_loss.append(total_loss.item())

    # 최종 결과 확인
    Jr_final, Jp_final = pinn.get_parameters()
    print("-" * 40)
    print(f"최종 결과 파라미터:")
    print(f"Jr (Rotary Arm): {Jr_final.item():.6e} (Ref: ~5.7e-5)")
    print(f"Jp (Pendulum)  : {Jp_final.item():.6e} (Ref: ~3.3e-5)")
    print("-" * 40)

    # 그래프 그리기
    with torch.no_grad():
        pred_x = pinn(t_data_norm).cpu().numpy()
        true_x = x_data.cpu().numpy()
        # X축을 실제 시간으로 변환
        t_plot = t_data_norm.cpu().numpy() * (t_max - t_min) + t_min

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(t_plot, true_x[:, 0], 'k.', label='GT Theta', markersize=2, alpha=0.3)
    plt.plot(t_plot, pred_x[:, 0], 'r-', label='PINN Theta', linewidth=1.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (rad)')
    plt.title('Rotary Arm (Theta)')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(t_plot, true_x[:, 1], 'k.', label='GT Alpha', markersize=2, alpha=0.3)
    plt.plot(t_plot, pred_x[:, 1], 'b-', label='PINN Alpha', linewidth=1.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (rad)')
    plt.title('Pendulum (Alpha)')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()