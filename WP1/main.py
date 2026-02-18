import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from scipy.special import softmax

# ---------------------------------------------------------
# 1. 설정 관리
# ---------------------------------------------------------

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, filename)
    
    # 파일이 아예 없을 때 생성해주는 초기 템플릿입니다.
    # Python 코드 내부에 숨겨진 default 값은 사용하지 않지만,
    # 최초 실행 시 파일 생성을 위한 뼈대는 필요합니다.
    default_template = {
        'system': {'n_particles': 20, 'dimension': 3, 'beta': 5.0},
        'matrices': {
            'A_mode': "composite", 
            'epsilon': 2.0,
            
            # [S 설정] 
            'S_part': {'type': "random_symmetric"},
            'seed_S': 1234,  # Config 파일에 기록될 초기값 (사용자가 yaml에서 수정 가능)
            
            # [K 설정]
            'K_part': {'type': "random_skew"},
            'seed_K': 5678,  # Config 파일에 기록될 초기값
            
            # [V 설정]
            'V_type': "custom_eigenvalues",
            'V_eigenvalues': [5.0, 1.0, -5.0] 
        },
        'simulation': {'dt': 0.01, 't_max': 10.0, 'method': "rk4"},
        'visualization': {'show_trails': True, 'trail_length': 100, 'interval': 30}
    }

    if not os.path.exists(config_path):
        print(f"[Info] '{filename}' not found. Creating template config...")
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(default_template, f, default_flow_style=False, allow_unicode=True)
        return default_template

    print(f"[Info] Loading config from: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

# ---------------------------------------------------------
# 2. 시뮬레이션 엔진 (RK4) - Config 의존성 강화
# ---------------------------------------------------------

class SphereSimulation:
    def __init__(self, config):
        self.cfg = config
        self.N = config['system']['n_particles']
        self.d = config['system']['dimension']
        self.beta = config['system']['beta']
        self.dt = config['simulation']['dt']
        
        # 입자 초기 위치 (전역 시드 혹은 별도 설정 가능, 여기서는 numpy 기본 사용)
        self.X = np.random.randn(self.N, self.d)
        self.X /= np.linalg.norm(self.X, axis=1, keepdims=True)
        
        # 행렬 초기화
        self.A = self._init_matrix_A()
        self.V, self.V_eigvals, self.V_eigvecs = self._init_matrix_V()
        
        self.history = [self.X.copy()]

    def _generate_matrix(self, config_part, seed):
        """
        주어진 config와 seed를 사용하여 행렬을 생성합니다.
        seed 값은 호출하는 쪽(config)에서 반드시 넘겨주어야 합니다.
        """
        m_type = config_part['type']
        d = self.d
        
        # Config에서 넘어온 seed를 사용하여 독립적인 RNG 생성
        # (seed가 None이면 매번 랜덤, 정수면 고정)
        rng = np.random.default_rng(seed)
        
        print(f"   -> Generating '{m_type}' using seed: {seed}")

        # --- Symmetric Options (For S) ---
        if m_type == "identity":
            return np.eye(d)
        
        elif m_type == "random_symmetric":
            M = rng.standard_normal((d, d))
            return (M + M.T) / 2
        
        elif m_type == "custom_eigenvalues":
            eigvals = np.array(config_part['eigenvalues'])
            if len(eigvals) != d:
                eigvals = np.resize(eigvals, d)
            
            H = rng.standard_normal((d, d))
            Q, _ = np.linalg.qr(H)
            
            return Q @ np.diag(eigvals) @ Q.T

        # --- Asymmetric/Skew Options (For K) ---
        elif m_type == "random_normal":
            return rng.standard_normal((d, d))
        
        elif m_type == "random_skew":
            M = rng.standard_normal((d, d))
            return (M - M.T) / 2

        elif m_type == "rotation_2d":
            K = np.zeros((d, d))
            K[0, 1] = 1.0
            K[1, 0] = -1.0
            return K

        else:
            raise ValueError(f"Unknown matrix type: {m_type}")

    def _init_matrix_A(self):
        """
        config.yaml에 있는 seed_S, seed_K 값을 직접 읽어와 행렬을 생성합니다.
        코드 내부 기본값(default)을 사용하지 않습니다.
        """
        matrices_cfg = self.cfg['matrices']
        mode = matrices_cfg.get('A_mode', 'random_symmetric')

        if mode == "random_symmetric":
            # 단순 모드일 때도 Config의 seed_S를 사용할지 여부는 선택사항이나,
            # 여기서는 composite 모드 위주로 처리합니다.
            M = np.random.randn(self.d, self.d)
            return (M + M.T) / 2
        
        elif mode == "composite":
            epsilon = matrices_cfg['epsilon']
            
            # [수정됨] .get(key, default)를 쓰지 않고 직접 접근합니다.
            # config.yaml에 해당 키가 없으면 KeyError가 발생하도록 하여
            # 사용자가 config를 명확히 작성하게 강제합니다.
            seed_S = matrices_cfg['seed_S']
            seed_K = matrices_cfg['seed_K']
            
            print(f"[Init A] Constructing Composite Matrix from Config...")

            # 1. S 생성 (Config의 seed_S 사용)
            S_cfg = matrices_cfg['S_part']
            S = self._generate_matrix(S_cfg, seed=seed_S)
            
            # 2. K 생성 (Config의 seed_K 사용)
            K_cfg = matrices_cfg['K_part']
            K = self._generate_matrix(K_cfg, seed=seed_K)
            
            is_S_sym = np.allclose(S, S.T)
            print(f"[Init A] Result: S(Sym={is_S_sym}) + {epsilon} * K")
            
            return S + (epsilon * K)
            
        else:
            return np.eye(self.d)

    def _init_matrix_V(self):
        m_type = self.cfg['matrices']['V_type']
        
        # V 행렬도 시드 제어가 필요하다면 config에 seed_V를 추가하여 처리 가능합니다.
        # 현재는 전역 랜덤을 사용합니다.
        H = np.random.randn(self.d, self.d)
        Q, _ = np.linalg.qr(H)
        
        if m_type == "identity":
            return np.eye(self.d), np.ones(self.d), np.eye(self.d)
        elif m_type == "custom_eigenvalues":
            eigvals = np.array(self.cfg['matrices']['V_eigenvalues'])
            if len(eigvals) != self.d:
                eigvals = np.resize(eigvals, self.d)
            Lambda = np.diag(eigvals)
            V = Q @ Lambda @ Q.T
            return V, eigvals, Q
        else:
            raise ValueError(f"Unknown V_type: {m_type}")

    def compute_dynamics(self, X):
        XA = X @ self.A 
        logits = self.beta * (XA @ X.T) 
        
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        weights = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        XV = X @ self.V.T 
        force = weights @ XV 
        
        dot_products = np.sum(force * X, axis=1, keepdims=True)
        projection = force - dot_products * X
        return projection

    def step(self):
        X = self.X
        dt = self.dt
        
        k1 = self.compute_dynamics(X)
        
        X_k2 = X + 0.5 * dt * k1
        X_k2 /= np.linalg.norm(X_k2, axis=1, keepdims=True)
        k2 = self.compute_dynamics(X_k2)
        
        X_k3 = X + 0.5 * dt * k2
        X_k3 /= np.linalg.norm(X_k3, axis=1, keepdims=True)
        k3 = self.compute_dynamics(X_k3)
        
        X_k4 = X + dt * k3
        X_k4 /= np.linalg.norm(X_k4, axis=1, keepdims=True)
        k4 = self.compute_dynamics(X_k4)
        
        self.X = X + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        self.X /= np.linalg.norm(self.X, axis=1, keepdims=True)
        
        self.history.append(self.X.copy())

    def run(self):
        steps = int(self.cfg['simulation']['t_max'] / self.cfg['simulation']['dt'])
        print(f"Simulating {steps} steps (Method: RK4)...")
        for _ in range(steps):
            self.step()
        print("Simulation Complete.")

# ---------------------------------------------------------
# 3. 시각화
# ---------------------------------------------------------

def update_graph(num, data, trail_lines, points, config, time_text):
    current_X = data[num]
    
    # 1. 입자 위치 업데이트
    points.set_data(current_X[:, 0], current_X[:, 1])
    points.set_3d_properties(current_X[:, 2])
    
    # 2. 궤적 업데이트
    if config['visualization']['show_trails']:
        trail_len = config['visualization']['trail_length']
        start = max(0, num - trail_len)
        for i in range(len(trail_lines)):
            past = np.array([data[t][i] for t in range(start, num+1)])
            if len(past) > 0:
                trail_lines[i].set_data(past[:, 0], past[:, 1])
                trail_lines[i].set_3d_properties(past[:, 2])
                
    # 3. [추가] 시간 텍스트 업데이트
    dt = config['simulation']['dt']
    current_time = num * dt
    time_text.set_text(f"Time: {current_time:.2f}")
    
    return points, time_text, *trail_lines

def visualize(sim):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 구 와이어프레임
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    x = np.cos(u)*np.sin(v)
    y = np.sin(u)*np.sin(v)
    z = np.cos(v)
    ax.plot_wireframe(x, y, z, color='gray', alpha=0.1)

    # V의 고유벡터 화살표
    colors = ['r', 'g', 'b', 'c', 'm', 'y']
    eig_scale = 1.2
    for i in range(sim.d):
        vec = sim.V_eigvecs[:, i]
        val = sim.V_eigvals[i]
        label = f"$\lambda={val:.1f}$"
        c = colors[i % len(colors)]
        ax.quiver(0, 0, 0, vec[0]*eig_scale, vec[1]*eig_scale, vec[2]*eig_scale, 
                  color=c, length=1.0, normalize=False, label=label, linewidth=2.5)
        ax.quiver(0, 0, 0, -vec[0]*eig_scale, -vec[1]*eig_scale, -vec[2]*eig_scale, 
                  color=c, length=1.0, normalize=False, linestyle='--')

    # 입자 및 궤적 초기화
    data = sim.history
    points, = ax.plot([], [], [], 'o', c='black', markersize=4)
    trail_lines = [ax.plot([], [], [], '-', linewidth=1, alpha=0.3)[0] for _ in range(sim.N)]
    
    # [추가] 시간 표시 텍스트 객체 생성 (좌측 상단)
    # text2D를 사용하여 3D 공간이 아닌 화면 좌표계(0~1)에 고정
    time_text = ax.text2D(0.05, 0.95, "Time: 0.00", transform=ax.transAxes, fontsize=12, color='black')

    ax.set_xlim([-1.2, 1.2]); ax.set_ylim([-1.2, 1.2]); ax.set_zlim([-1.2, 1.2])
    ax.set_title(f"Dynamics on $S^2$ (RK4)\n$V$ eigvals: {sim.V_eigvals}")
    ax.legend(loc='lower right')

    # 애니메이션 실행 (fargs에 time_text 추가)
    ani = animation.FuncAnimation(
        fig, update_graph, frames=len(data), fargs=(data, trail_lines, points, sim.cfg, time_text),
        interval=sim.cfg['visualization']['interval'], blit=False
    )
    plt.show()

def plot_final_snapshot(sim):
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 1. 구체 (Wireframe) - 옅게
    u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:20j]
    x = np.cos(u)*np.sin(v)
    y = np.sin(u)*np.sin(v)
    z = np.cos(v)
    ax.plot_wireframe(x, y, z, color='gray', alpha=0.1, linewidth=0.5)

    # 2. V의 고유벡터 (방향성 확인용)
    # V가 Identity면 의미 없지만, custom일 때 중요
    colors = ['r', 'g', 'b']
    scale = 1.1
    for i in range(min(sim.d, 3)): # 3차원까지만 표시
        vec = np.eye(sim.d)[i] # 만약 V가 Identity라면 축 방향
        # (실제 V eigvec 구현은 위 클래스에서 약식 처리했으므로 축으로 표시)
        ax.quiver(0, 0, 0, vec[0]*scale, vec[1]*scale, vec[2]*scale, 
                  color=colors[i], arrow_length_ratio=0.1, linewidth=2, alpha=0.5)
        ax.text(vec[0]*scale, vec[1]*scale, vec[2]*scale, f"Axis {i+1}", color=colors[i])

    # 3. 입자 (Final State) - 크고 진하게
    # 클러스터링 확인을 위해 반투명하게 겹쳐 보이게 함
    ax.scatter(sim.X[:, 0], sim.X[:, 1], sim.X[:, 2], 
               s=100, c='black', depthshade=True, alpha=0.8, label='Particles')

    # 설정 정보 표시
    title_str = (f"Final State at T={sim.cfg['simulation']['t_max']}\n"
                 f"Beta={sim.beta}, Epsilon={sim.cfg['matrices'].get('epsilon', 0)}")
    ax.set_title(title_str)
    
    # 뷰 조정
    ax.set_xlim([-1.2, 1.2]); ax.set_ylim([-1.2, 1.2]); ax.set_zlim([-1.2, 1.2])
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    
    plt.show()

if __name__ == "__main__":
    np.random.seed(9)
    if os.path.exists("config.yaml"):
        try:
            with open("config.yaml", 'r', encoding='utf-8') as f:
                yaml.safe_load(f)
        except:
            print("[Warning] config.yaml corrupted. Resetting.")
            os.remove("config.yaml")

    config = load_config()
    sim = SphereSimulation(config)
    sim.run()
    # visualize(sim) # video
    plot_final_snapshot(sim) # last moment