# Khảo sát môi trường CartPole-v1 (Mục 2)

Người thực hiện: Danh

## Môi trường thực nghiệm

- Python 3.12.5, gymnasium 1.4.0, numpy 2.5.5, matplotlib 3.11.2 (cài từ `requirements.txt`).
- Lệnh chạy (từ thư mục gốc): `python -m src.envs.explore_cartpole`
- Seed: 42 (cho cả `env.reset` và `env.action_space`).

## Kết quả in ra

| Thành phần | Giá trị |
|---|---|
| Observation space | `Box(4,)`, kiểu `float32` |
| Action space | `Discrete(2)`: 0 = đẩy trái, 1 = đẩy phải |
| Reward | +1 mỗi bước |
| Kết thúc (terminated) | \|vị trí xe\| > 2.4 hoặc \|góc thanh\| > 0.2094 rad (12°) |
| Kết thúc (truncated) | đạt 500 bước |

Khoảng giá trị của observation:

| Chỉ số | Ý nghĩa | Khoảng |
|---:|---|---|
| 0 | Vị trí xe | [-4.8, 4.8] |
| 1 | Vận tốc xe | (-∞, ∞) |
| 2 | Góc thanh (rad) | [-0.4189, 0.4189] (±24°) |
| 3 | Vận tốc góc của thanh | (-∞, ∞) |

Episode ngẫu nhiên (seed 42): observation ban đầu `[0.0274, -0.0061, 0.0359, 0.0197]`,
kết thúc sau **30 bước** do góc thanh vượt ngưỡng (góc cuối = -0.2152 rad), tổng reward = 30.
Mọi bước đều nhận reward = 1.0.

## Trả lời câu hỏi

**1. Observation có bao nhiêu chiều?**
4 chiều: vị trí xe, vận tốc xe, góc thanh, vận tốc góc của thanh.

**2. State space là liên tục hay rời rạc?**
Liên tục (`Box`, giá trị thực `float32`); hai thành phần vận tốc không bị chặn. Vì vậy để dùng
Dynamic Programming phải rời rạc hóa state (nhóm dùng 6 bins mỗi chiều, xem `src/mdp/discretization.py`).

**3. Action space là rời rạc hay liên tục?**
Rời rạc, `Discrete(2)`: 0 = đẩy xe sang trái, 1 = đẩy xe sang phải. Không có action "đứng yên".

**4. Reward được tính như thế nào?**
+1 cho mỗi bước thanh còn đứng, kể cả bước cuối. Không có phạt khi thất bại, nên return của một
episode bằng số bước sống sót (tối đa 500).

**5. Khi nào episode kết thúc?**
- `terminated = True` khi góc thanh vượt ±12° (≈ ±0.2094 rad) hoặc xe ra ngoài ±2.4 so với tâm.
- `truncated = True` khi đạt giới hạn 500 bước (time limit của CartPole-v1).

Lưu ý: khoảng của observation space (±4.8, ±24°) rộng gấp đôi ngưỡng kết thúc (±2.4, ±12°);
episode luôn dừng trước khi observation chạm biên của space.
