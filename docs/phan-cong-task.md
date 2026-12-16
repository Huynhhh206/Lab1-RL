# PHÂN CÔNG TASK — LAB 1

## Mục tiêu chung

- Hiểu mô hình Agent–Environment.
- Làm việc với Gymnasium.
- Phân tích State – Action – Reward – Episode.
- Xây dựng Random Agent.
- Mô hình hóa bài toán thành MDP rời rạc.
- Áp dụng Dynamic Programming bằng Value Iteration và Policy Iteration.

## Bảng phân công

| STT | Thành viên | Công việc | Input | Output |
|---:|---|---|---|---|
| 1 | Danh | Setup thư viện; khảo sát CartPole (observation/action space, reward, terminal); trả lời 5 câu hỏi mục 2 | — | `src/envs/explore_cartpole.py` và ghi chú |
| 2 | Trường | Khảo sát MountainCar tương tự Danh | — | `src/envs/explore_mountaincar.py` và ghi chú |
| 3 | Thịnh | Random Agent CartPole; ít nhất 100 episodes; learning curve; trả lời 4 câu hỏi mục 3 | Kết quả khảo sát CartPole | `src/agents/random_agent.py` |
| 4 | Huy | Random Agent MountainCar; ít nhất 100 episodes; learning curve | Kết quả khảo sát MountainCar | Phần MountainCar trong `src/agents/random_agent.py` |
| 5 | Quốc Huy | MDP formalization; state discretization; ước lượng `P_hat`, `R_hat` từ samples | Transitions từ Random Agent | `src/mdp/discretization.py`, `src/mdp/model_estimation.py` |
| 6 | Huynh | Value Iteration; Policy Iteration; so sánh hội tụ/tài nguyên; so sánh DP với Random Agent | MDP từ Quốc Huy | `src/mdp/value_iteration.py`, `src/mdp/policy_iteration.py` |

## Thứ tự phụ thuộc

1. Danh và Trường khảo sát môi trường.
2. Thịnh và Huy chạy Random Agent, lưu transitions.
3. Quốc Huy rời rạc hóa state và ước lượng MDP.
4. Huynh triển khai Value Iteration, Policy Iteration.
5. Cả nhóm đánh giá policy trong môi trường gốc và hoàn thiện báo cáo.

## Định dạng transitions thống nhất

Mỗi dòng JSONL là một transition:

```json
{"state": [0.0, 0.0, 0.0, 0.0], "action": 0, "reward": 1.0, "next_state": [0.0, 0.0, 0.0, 0.0], "terminated": false, "truncated": false}
```

- `state`, `next_state`: observation gốc, chưa rời rạc hóa.
- `action`: số nguyên.
- `reward`: số thực.
- `terminated`, `truncated`: hai cờ kết thúc riêng biệt của Gymnasium.

## Giao diện chạy mẫu

```powershell
python -m src.envs.explore_cartpole
python -m src.envs.explore_mountaincar

python -m src.agents.random_agent --env all --episodes 100 --seed 42

python -m src.mdp.model_estimation --env cartpole
python -m src.mdp.model_estimation --env mountaincar

python -m src.mdp.value_iteration --model results/models/cartpole_mdp.json
python -m src.mdp.policy_iteration --model results/models/cartpole_mdp.json

python -m src.mdp.evaluate_policy --env cartpole --policy results/models/cartpole_value_iteration_policy.npz
```

## Quy ước bàn giao

- Chạy lệnh từ thư mục gốc `Lab1`.
- Giữ định dạng transitions như trên.
- Không tự ý đổi tên file/hàm hoặc định dạng dữ liệu khi chưa trao đổi.
- Ghi rõ seed, số episodes, bins, gamma và theta.
- Lưu hình trong `results/plots/`, dữ liệu trong `results/data/`, model trong `results/models/`.
