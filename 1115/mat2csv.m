% 1. .mat 파일 불러오기 (워크스페이스에 'ans' 변수가 생성됨)
load('time_0.003(1).mat');

% 2. 데이터가 (5, N) 형식이므로 (N, 5) 형태로 전치
data = ans'; % 'ans' 변수를 전치 (transpose)

% 3. 변수 이름(헤더) 정의
varNames = {
    'time_t', ...
    'pendulum_alpha', ...
    'servo_arm_theta', ...
    'pendulum_alpha_dot', ...
    'input_V'
};
% 참고: MATLAB 변수명 규칙상 괄호()나 특수문자 대신 _(언더스코어) 사용을 권장합니다.

% 4. 데이터를 테이블로 변환
T = array2table(data, 'VariableNames', varNames);

% 5. 테이블을 CSV 파일로 저장 (한글 깨짐 방지를 위해 'Encoding' 지정)
outputFileName = 'time_0.003(1)_with_headers_matlab.csv';
writetable(T, outputFileName, 'Encoding', 'UTF-8');

disp(['CSV 파일 저장이 완료되었습니다: ', outputFileName]);