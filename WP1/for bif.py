import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D

# ---------------------------------------------------------
# 1. 시스템 초기화 (행렬 + 초기 위치 고정)
# ---------------------------------------------------------

class SystemInitializer:
    def __init__(self, config):
        self.d = config['system']['dimension']
        self.N = config['system']['n_particles']
        self.cfg_m = config['matrices']
        
        print("[SystemInit] Generating FIXED matrices and initial positions...")
        
        # 1. 행렬 생성
        self.S = self._generate_matrix(self.cfg_m['S_part'], self.cfg_m['seed_S'])
        self.K = self._generate_matrix(self.cfg_m['K_part'], self.cfg_m['seed_K'])
        self.K = np.array([[0,1,1],[0,0,1],[0,0,0]])*(-1)
        np.set_printoptions(precision=2, suppress=True)
        print(self.S, "\n+\n", self.K)
        self.V = self._init_matrix_V()
        
        # 2. 초기 위치(X0) 고정
        rng_x = np.random.default_rng(2024)
        self.X0 = rng_x.standard_normal((self.N, self.d))
        self.X0 /= np.linalg.norm(self.X0, axis=1, keepdims=True)

    def _generate_matrix(self, cfg_part, seed):
        m_type = cfg_part.get('type', 'random_symmetric')
        rng = np.random.default_rng(seed)
        d = self.d
        
        if m_type == "random_symmetric":
            M = rng.standard_normal((d, d))
            return (M + M.T) / 2
        elif m_type == "identity":
            return np.eye(d)
        elif m_type == "random_skew":
            M = rng.standard_normal((d, d))
            return (M - M.T) / 2
        elif m_type == "rotation_2d":
            K = np.zeros((d, d))
            K[0, 1] = 1.0; K[1, 0] = -1.0
            return K
        else: 
            return rng.standard_normal((d, d))

    def _init_matrix_V(self):
        v_type = self.cfg_m.get('V_type', 'custom')
        if v_type == "identity":
            return np.eye(self.d)
        else:
            rng_v = np.random.default_rng(999)
            H = rng_v.standard_normal((self.d, self.d))
            Q, _ = np.linalg.qr(H)
            eigvals = np.array(self.cfg_m['V_eigenvalues'])
            if len(eigvals) != self.d: eigvals = np.resize(eigvals, self.d)
            return Q @ np.diag(eigvals) @ Q.T

# ---------------------------------------------------------
# 2. 시뮬레이션 엔진 (History 기록 기능 추가)
# ---------------------------------------------------------

class SphereSimulation:
    def __init__(self, config, system_data, epsilon):
        self.cfg = config
        self.beta = config['system']['beta']
        self.dt = config['simulation']['dt']
        
        # 행렬 결합 및 초기화
        self.A = system_data.S + (epsilon * system_data.K)
        self.V = system_data.V
        self.X = system_data.X0.copy()

    def compute_dynamics(self, X):
        logits = self.beta * (X @ self.A @ X.T)
        weights = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        weights /= np.sum(weights, axis=1, keepdims=True)
        
        force = weights @ (X @ self.V.T)
        projection = force - np.sum(force * X, axis=1, keepdims=True) * X
        return projection

    def run_history(self):
        """
        전체 시간 스텝을 미리 계산하여 History 배열로 반환
        """
        steps = int(self.cfg['simulation']['t_max'] / self.dt)
        history = np.zeros((steps, self.X.shape[0], self.X.shape[1]))
        
        # 초기 상태 저장
        history[0] = self.X.copy()
        
        for t in range(1, steps):
            # RK4 Solver
            k1 = self.compute_dynamics(self.X)
            x2 = self.X + 0.5 * self.dt * k1; x2 /= np.linalg.norm(x2, axis=1, keepdims=True)
            k2 = self.compute_dynamics(x2)
            x3 = self.X + 0.5 * self.dt * k2; x3 /= np.linalg.norm(x3, axis=1, keepdims=True)
            k3 = self.compute_dynamics(x3)
            x4 = self.X + self.dt * k3; x4 /= np.linalg.norm(x4, axis=1, keepdims=True)
            k4 = self.compute_dynamics(x4)
            
            self.X += (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            self.X /= np.linalg.norm(self.X, axis=1, keepdims=True)
            
            history[t] = self.X.copy()
            
        return history

# ---------------------------------------------------------
# 3. 메인 실행 및 애니메이션
# ---------------------------------------------------------

def update_all(frame_idx, histories, scatters, time_text, dt, frame_skip):
    """
    애니메이션 업데이트 함수: 모든 서브플롯을 동시에 갱신
    """
    real_step = frame_idx * frame_skip
    
    # 시뮬레이션 끝에 도달하면 멈춤
    if real_step >= len(histories[0]):
        return scatters + [time_text]

    current_time = real_step * dt
    time_text.set_text(f"Time: {current_time:.2f}")

    for i, history in enumerate(histories):
        # 각 엡실론 시나리오의 현재 스텝 데이터 가져오기
        data = history[real_step]
        
        # 3D Scatter 업데이트 (x, y, z)
        scatters[i]._offsets3d = (data[:, 0], data[:, 1], data[:, 2])

    return scatters + [time_text]

if __name__ == "__main__":
    # 1. Config 로드
    try:
        base_path = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_path, "config.yaml")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"Config Load Error: {e}")
        exit(1)

    # 2. 시스템 데이터 초기화
    system_data = SystemInitializer(config)
    eps_list = config['matrices'].get('epsilons', [0, 5, 15])
    
    # 3. 데이터 사전 계산 (Pre-calculation)
    print("Pre-calculating trajectories for all epsilons...")
    all_histories = []
    
    for eps in eps_list:
        # print(f" -> Simulating Epsilon = {eps}")
        sim = SphereSimulation(config, system_data, eps)
        history = sim.run_history()
        all_histories.append(history)
    
    print("Calculations complete. Preparing animation...")

    # 4. 애니메이션 설정
    n_plots = len(eps_list)
    cols = 3
    rows = (n_plots + cols - 1) // cols
    
    # Figure 생성
    fig = plt.figure(figsize=(4 * cols, 4 * rows))
    scatters = []
    axes = []

    # 서브플롯 초기화
    for i, eps in enumerate(eps_list):
        ax = fig.add_subplot(rows, cols, i+1, projection='3d')
        axes.append(ax)
        
        # 구 와이어프레임 (배경)
        u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
        ax.plot_wireframe(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v), 
                          color='gray', alpha=0.1, linewidth=0.5)
        
        # 색상 설정 (Epsilon에 따라 변화)
        color = plt.cm.coolwarm(i / max(1, n_plots - 1))
        
        # 초기 Scatter 객체 생성 (데이터는 비워둠)
        scat = ax.scatter([], [], [], s=60, c=[color], alpha=0.9, edgecolors='k')
        scatters.append(scat)
        
        ax.set_title(f"$\epsilon = {eps}$")
        ax.set_xlim([-1.1, 1.1]); ax.set_ylim([-1.1, 1.1]); ax.set_zlim([-1.1, 1.1])
        ax.set_axis_off() # 축 숨김 (깔끔하게)

    # 타이틀 및 시간 텍스트
    v_mode = config['matrices'].get('V_type', 'custom')
    plt.suptitle(f"Simultaneous Dynamics Evolution (V={v_mode})", fontsize=16)
    time_text = fig.text(0.5, 0.92, "Time: 0.00", ha='center', fontsize=14, color='black')

    # 5. 애니메이션 실행
    # frame_skip: 모든 스텝을 다 그리면 느리므로, 5~10 스텝마다 한 번씩 그림
    frame_skip = 5 
    total_steps = len(all_histories[0])
    frames = total_steps // frame_skip

    ani = animation.FuncAnimation(
        fig, 
        update_all, 
        frames=frames,
        fargs=(all_histories, scatters, time_text, config['simulation']['dt'], frame_skip),
        interval=30, # ms 단위 (속도 조절)
        blit=False
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.90])
    plt.show()
    
    # 비디오로 저장하고 싶으면 아래 주석 해제 (ffmpeg 필요)
    # ani.save('bifurcation_evolution.mp4', writer='ffmpeg', fps=30)