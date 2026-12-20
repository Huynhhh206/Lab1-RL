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
    ├── khao-sat-cartpole.md
    ├── khao-sat-mountaincar.md
    └── bao-cao-dp-cartpole.md
```

## 3. Cài đặt

**Yêu cầu:** Khuyến nghị sử dụng Python 3.10–3.12. Thực hiện các bước dưới đây theo đúng thứ tự.

### Bước 1. Mở thư mục dự án

Mở PowerShell (Windows) hoặc Terminal (macOS), sau đó di chuyển đến thư mục dự án:

```bash
cd đường_dẫn_đến/Lab1
```

Thay `đường_dẫn_đến/Lab1-RL` bằng đường dẫn thực tế trên máy của bạn.

### Bước 2. Tạo môi trường ảo

Tạo môi trường ảo có tên `.venv` để cài đặt thư viện riêng cho dự án.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
```

**macOS (Terminal):**

```bash
python3.12 -m venv .venv
```

### Bước 3. Kích hoạt môi trường ảo

Chọn lệnh tương ứng với hệ điều hành đang sử dụng.

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS (Terminal):**

```bash
source .venv/bin/activate
```

Sau khi kích hoạt thành công, tên môi trường `(.venv)` sẽ xuất hiện ở đầu dòng lệnh.

### Bước 4. Cài đặt thư viện

Sau khi đã kích hoạt môi trường ảo, thực hiện các lệnh sau. Các lệnh này dùng chung cho cả Windows và macOS:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 5. Kiểm tra cài đặt

Kiểm tra phiên bản Python:

```bash
python --version
```

Có thể kiểm tra các thư viện đã cài bằng lệnh:

```bash
pip list
```

### Lưu ý

- Nếu máy chưa cài Python 3.12, hãy cài đặt Python trước khi thực hiện các bước trên. Trên macOS, có thể cài Python 3.12 bằng Homebrew với lệnh `brew install python@3.12` nếu đã cài Homebrew.
- Nếu PowerShell chặn việc kích hoạt môi trường ảo, có thể kích hoạt tạm thời trong cửa sổ hiện tại bằng lệnh:

  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  .\.venv\Scripts\Activate.ps1
  ```

- Mỗi thành viên cần tạo môi trường ảo `.venv` riêng trên máy của mình.
- Không đưa thư mục `.venv` lên GitHub.
- Khi mở cửa sổ PowerShell hoặc Terminal mới, cần kích hoạt lại môi trường ảo trước khi chạy chương trình.
- Để thoát khỏi môi trường ảo, sử dụng lệnh chung:

  ```bash
  deactivate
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

Bins mặc định (cấu hình trong `ENV_CONFIGS` ở `src/mdp/model_estimation.py`):
- CartPole: `[6, 6, 12, 12]`.
- MountainCar: `[20, 20]`.

Số bins hiện cố định trong code, không có tham số dòng lệnh để đổi — muốn thử bins khác
thì sửa trực tiếp `ENV_CONFIGS`.

Kết quả được lưu trong `results/models/`.

### Bước 4 — Chạy Dynamic Programming (chỉ áp dụng cho CartPole theo yêu cầu đề bài)

```powershell
python -m src.mdp.value_iteration --model results/models/cartpole_mdp.json
python -m src.mdp.policy_iteration --model results/models/cartpole_mdp.json
```

Kết quả policy/value được lưu dạng `.npz`; convergence curve được lưu trong `results/plots/`.

### Bước 5 — Đánh giá policy trên môi trường gốc

```powershell
python -m src.mdp.evaluate_policy --env cartpole --policy results/models/cartpole_value_iteration_policy.npz --episodes 100 --seed 123
python -m src.mdp.evaluate_policy --env cartpole --policy results/models/cartpole_policy_iteration_policy.npz --episodes 100 --seed 123
```

Dùng cùng `--episodes` và `--seed` cho cả hai policy (và cho Random Agent) khi so sánh,
để kết quả công bằng. Chi tiết số liệu và phân tích: `reports/bao-cao-dp-cartpole.md`.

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
