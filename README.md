# LAB 1 — Reinforcement Learning cơ bản

## 1. Tổng quan

Lab 1 sử dụng hai môi trường Gymnasium là **CartPole-v1** và **MountainCar-v0** để thực hành các khái niệm nền tảng của Reinforcement Learning.

### Mục tiêu
- Hiểu mô hình Agent–Environment.
- Làm việc với thư viện Gymnasium.
- Phân tích State – Action – Reward – Episode.
- Xây dựng Random Agent.
- Mô hình hóa bài toán thành MDP.
- Áp dụng Dynamic Programming trên MDP rời rạc.

### Quy trình thực hiện
1. Khảo sát observation space, action space, reward và điều kiện kết thúc.
2. Chạy Random Agent tối thiểu 100 episodes, vẽ learning curve và lưu transitions.
3. Rời rạc hóa observation liên tục thành state index.
4. Ước lượng MDP từ dữ liệu: transition probability `P_hat` và reward `R_hat`.
5. Chạy Value Iteration và Policy Iteration.
6. Đánh giá policy trên môi trường Gymnasium gốc và so sánh với Random Agent.

**Lưu ý:** CartPole và MountainCar có observation liên tục. Dynamic Programming tiêu chuẩn cần MDP hữu hạn, do đó phải rời rạc hóa state trước. Kết quả phụ thuộc số bins và chất lượng dữ liệu thu thập.

## 2. Cấu trúc thư mục

```text
Lab1/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── phan-cong-task.md
│   └── lab1-overview.md
├── src/
│   ├── envs/
│   │   ├── explore_cartpole.py
│   │   └── explore_mountaincar.py
│   ├── agents/
│   │   └── random_agent.py
│   ├── mdp/
│   │   ├── discretization.py
│   │   ├── model_estimation.py
│   │   ├── value_iteration.py
│   │   ├── policy_iteration.py
│   │   └── evaluate_policy.py
│   └── utils/
│       └── plotting.py
├── notebooks/
├── results/
│   ├── data/
│   ├── models/
│   └── plots/
└── reports/
```

## 3. Cài đặt

Khuyến nghị Python 3.10–3.12.

### Windows PowerShell

```powershell
cd đường_dẫn_đến\Lab1
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường, có thể gọi Python trực tiếp:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 4. Hướng dẫn chạy

Tất cả lệnh chạy từ thư mục gốc `Lab1`.

### Bước 1 — Khảo sát môi trường

```powershell
python -m src.envs.explore_cartpole
python -m src.envs.explore_mountaincar
```

### Bước 2 — Chạy Random Agent và thu thập dữ liệu

```powershell
python -m src.agents.random_agent --env all --episodes 100 --seed 42
```

Có thể chạy riêng:

```powershell
python -m src.agents.random_agent --env cartpole --episodes 100
python -m src.agents.random_agent --env mountaincar --episodes 100
```

Kết quả:
- `results/data/cartpole_transitions.jsonl`
- `results/data/mountaincar_transitions.jsonl`
- File summary JSON tương ứng.
- Learning curve trong `results/plots/`.

### Bước 3 — Ước lượng MDP từ transitions

```powershell
python -m src.mdp.model_estimation --env cartpole
python -m src.mdp.model_estimation --env mountaincar
```

Bins mặc định:
- CartPole: `[6, 6, 6, 6]`.
- MountainCar: `[20, 20]`.

Có thể thay đổi số bins, ví dụ:

```powershell
python -m src.mdp.model_estimation --env mountaincar --bins 15 15
```

Kết quả được lưu trong `results/models/`.

### Bước 4 — Chạy Dynamic Programming

```powershell
python -m src.mdp.value_iteration --model results/models/cartpole_mdp.json
python -m src.mdp.policy_iteration --model results/models/cartpole_mdp.json

python -m src.mdp.value_iteration --model results/models/mountaincar_mdp.json
python -m src.mdp.policy_iteration --model results/models/mountaincar_mdp.json
```

Kết quả policy/value được lưu dạng `.npz`; convergence curve được lưu trong `results/plots/`.

### Bước 5 — Đánh giá policy trên môi trường gốc

Ví dụ với policy từ Value Iteration:

```powershell
python -m src.mdp.evaluate_policy --env cartpole --policy results/models/cartpole_value_iteration_policy.npz --episodes 30
python -m src.mdp.evaluate_policy --env mountaincar --policy results/models/mountaincar_value_iteration_policy.npz --episodes 30
```

Đổi tên file policy sang `policy_iteration_policy.npz` nếu muốn đánh giá Policy Iteration.

## 5. Kết quả cần nộp

- Mã nguồn khảo sát CartPole và MountainCar.
- Random Agent tối thiểu 100 episodes cho mỗi môi trường.
- Learning curve và thống kê return/episode length.
- Phương pháp rời rạc hóa state, số bins.
- MDP ước lượng (`P_hat`, `R_hat`) và thống kê độ bao phủ state-action.
- Kết quả Value Iteration, Policy Iteration và convergence curve.
- Bảng so sánh DP với Random Agent trên môi trường gốc.
- Báo cáo tiếng Việt trong `reports/`.

## 6. Giới hạn của code mẫu cần hiểu khi báo cáo

- Random Agent không học; learning curve chỉ là baseline, không kỳ vọng tăng đều.
- Cặp state-action chưa được quan sát được gán self-loop và reward 0 để thuật toán có mô hình đầy đủ. Đây là giả định, không phải dữ liệu thật.
- `truncated` được xem như terminal khi ước lượng MDP. Đây là xấp xỉ episodic.
- Random Agent có thể không khám phá đủ state-action; vì vậy MDP ước lượng có thể sai lệch.
- CartPole có 4 chiều state; tăng bins làm số state tăng theo tích các chiều.
- Kết quả DP cần được đánh giá lại trên environment gốc, không chỉ dựa vào value trong MDP ước lượng.

## 7. Quy ước nhóm

- Chạy lệnh từ thư mục gốc.
- Lưu transitions ở định dạng JSONL do Random Agent tạo.
- Lưu dữ liệu, model, hình đúng thư mục.
- Ghi rõ seed và tham số thí nghiệm.
- Trao đổi trước khi thay đổi giao diện hàm hoặc định dạng dữ liệu.

Chi tiết phân công tại [`docs/phan-cong-task.md`](docs/phan-cong-task.md).
