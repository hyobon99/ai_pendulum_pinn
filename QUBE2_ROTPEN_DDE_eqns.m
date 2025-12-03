%% QUBE2 Rotary Pendulum with Delay Differential Equations (DDE)
% 이 파일은 입력-모터 제어 사이의 지연시간을 고려한 DDE 모델입니다.

% 시스템 파라미터 로드
run('qube2_rotpen_param.m');

%% 지연 시간 파라미터 정의
tau_input = 0.001;    % 입력 지연 (초) - 제어 입력에서 모터까지
tau_sensor = 0.0005;  % 센서 지연 (초) - 엔코더 측정에서 피드백까지
tau_computing = 0.0002; % 컴퓨팅 지연 (초) - 제어 알고리즘 처리 시간

%% 전체 지연 시간
tau_total = tau_input + tau_sensor + tau_computing;

%% 상태 변수 정의
% x1 = theta (arm angle)
% x2 = alpha (pendulum angle) 
% x3 = theta_dot (arm angular velocity)
% x4 = alpha_dot (pendulum angular velocity)

%% DDE 형태의 시스템 방정식
% 기존 상태 공간: dx/dt = A*x + B*u
% DDE 형태: dx/dt = A*x(t) + B*u(t-tau_total) + A_del*x(t-tau_sensor)

% 총 관성 모멘트
Jt = Jr*Jp + Mp*(Lp/2)^2*Jr + Jp*Mp*Lr^2;

% 시스템 행렬 A (즉시 피드백)
A = [0 0 1 0;
     0 0 0 1;
     0 Mp^2*(Lp/2)^2*Lr*g/Jt -Dr*(Jp+Mp*(Lp/2)^2)/Jt -Mp*(Lp/2)*Lr*Dp/Jt;
     0 Mp*g*(Lp/2)*(Jr+Mp*Lr^2)/Jt -Mp*(Lp/2)*Lr*Dr/Jt -Dp*(Jr+Mp*Lr^2)/Jt];

% 입력 행렬 B (지연된 입력)
B = [0; 0; (Jp+Mp*(Lp/2)^2)/Jt; Mp*(Lp/2)*Lr/Jt];

% 센서 지연을 위한 행렬 A_del (지연된 상태 피드백)
A_del = zeros(4,4);  % 필요시 센서 지연 보상 항 추가

% 액추에이터 다이나믹스 추가
B = kt * B / Rm;
A(3,3) = A(3,3) - kt*kt/Rm*B(3);
A(4,3) = A(4,3) - kt*kt/Rm*B(4);

%% DDE 함수 정의
function dxdt = qube2_dde(t, x, x_delayed, u_delayed, A, B, A_del)
    % DDE 시스템 방정식
    % dx/dt = A*x(t) + A_del*x(t-tau_sensor) + B*u(t-tau_total)
    
    dxdt = A * x + A_del * x_delayed + B * u_delayed;
end

%% 지연된 입력 함수 정의
function u_delayed = delayed_input(t, tau_total, control_law)
    % 시간 t에서 지연된 제어 입력 계산
    if t >= tau_total
        u_delayed = control_law(t - tau_total);
    else
        u_delayed = 0; % 초기 조건
    end
end

%% 지연된 상태 함수 정의  
function x_delayed = delayed_state(t, tau_sensor, state_history)
    % 시간 t에서 지연된 상태 계산
    if t >= tau_sensor && ~isempty(state_history)
        % 보간을 통해 정확한 지연된 상태 계산
        t_delayed = t - tau_sensor;
        if t_delayed >= state_history.t(1)
            x_delayed = interp1(state_history.t, state_history.x, t_delayed, 'linear', 'extrap');
        else
            x_delayed = state_history.x(1,:)'; % 초기 상태 사용
        end
    else
        x_delayed = zeros(4,1); % 초기 조건
    end
end

%% DDE 시스템을 위한 초기 조건
% 초기 상태 벡터
x0 = [0; pi; 0; 0]; % theta=0, alpha=pi(수직하향), theta_dot=0, alpha_dot=0

% 지연 시간 벡터
delays = [tau_sensor, tau_total];

% 초기 히스토리 함수 (t <= 0에서의 해)
function hist = history_function(t)
    % t <= 0에서의 초기 히스토리
    hist = [0; pi; 0; 0]; % 초기 상태로 설정
end

%% 제어기 파라미터 (LQR 게인)
% 균형점에서의 LQR 게인 (예시값)
K = [1.0, 10.0, 0.1, 0.5]; % [theta, alpha, theta_dot, alpha_dot]

%% DDE 솔버를 위한 설정
dde_options = ddeset('RelTol', 1e-6, 'AbsTol', 1e-8, 'MaxStep', 0.001);

fprintf('DDE 시스템 설정 완료\n');
fprintf('입력 지연: %.4f 초\n', tau_input);
fprintf('센서 지연: %.4f 초\n', tau_sensor);
fprintf('컴퓨팅 지연: %.4f 초\n', tau_computing);
fprintf('총 지연: %.4f 초\n', tau_total);
