> **Lưu ý:** các con số trong file này (11.306 samples, 329 cặp quan sát, Policy Iteration 8 vòng, return 185,14 so với 21,75)
> lấy từ lần chạy trước với **500 episodes** và `argmax` thuần khi chọn action. Số liệu mới nhất, khớp với dữ liệu hiện có
> trong `results/` (và với mã đã xử lý trường hợp hòa Q), nằm trong [`bao-cao-tong-hop.md`](bao-cao-tong-hop.md),
> được sinh tự động bằng `python -m src.utils.generate_report`. Phần phân tích định tính bên dưới vẫn có giá trị tham khảo.

# Dynamic Programming trên CartPole (Mục 4.4, 4.5, 5)

Người thực hiện: Huynh

## Môi trường thực nghiệm

- Python 3.12, gymnasium, numpy, matplotlib (`requirements.txt`).
- MDP đầu vào: `results/models/cartpole_mdp.json`, tạo bằng:
  ```powershell
  python -m src.mdp.model_estimation --env cartpole
  ```
  (dữ liệu từ `results/data/cartpole_transitions.jsonl` — 11.306 samples của Thịnh).
- Lệnh chạy DP (từ thư mục gốc repo):
  ```powershell
  python -m src.mdp.value_iteration --model results/models/cartpole_mdp.json
  python -m src.mdp.policy_iteration --model results/models/cartpole_mdp.json
  python -m src.mdp.evaluate_policy --env cartpole --policy results/models/cartpole_value_iteration_policy.npz --episodes 100 --seed 123
  python -m src.mdp.evaluate_policy --env cartpole --policy results/models/cartpole_policy_iteration_policy.npz --episodes 100 --seed 123
  ```
- Toàn bộ quá trình được tái hiện trong `notebooks/03_mdp_dp.ipynb`.

## MDP đang dùng

| Thành phần | Giá trị |
|---|---|
| Bins mỗi chiều | `[6, 6, 12, 12]` (cart position, cart velocity, pole angle, pole angular velocity) |
| Tổng số state | 5.184 |
| Số action | 2 |
| Tổng số samples | 11.306 |
| Số cặp (state, action) đã quan sát | 329 / 10.368 (**3,17%**) |
| Cặp chưa quan sát | gán self-loop, reward 0 (quy ước kỹ thuật — xem `model_estimation.py`) |

## 4.4 — Value Iteration vs Policy Iteration

Tham số: γ = 0.99, θ = 1e-6.

| | Số vòng lặp | Delta cuối | Thời gian chạy thực tế |
|---|---:|---:|---:|
| Value Iteration | 1.376 vòng | 9,96 × 10⁻⁷ | ≈ 9 giây |
| Policy Iteration | 8 vòng cải thiện | 9,83 × 10⁻⁷ (đánh giá cuối) | ≈ 17 giây |

Biểu đồ hội tụ: `results/plots/cartpole_value_iteration_convergence.png`,
`results/plots/cartpole_policy_iteration_convergence.png`, bản ghép đôi:
`results/plots/cartpole_dp_convergence_comparison.png`.

**Phương pháp nào hội tụ nhanh hơn?**
Theo **số vòng lặp**, Policy Iteration hội tụ nhanh hơn rất nhiều (8 vòng so với 1.376
vòng). Lý do: mỗi vòng cải thiện (outer loop) của Policy Iteration đã giải gần đúng toàn
bộ bài toán đánh giá policy trước khi cải thiện policy, nên mỗi bước "tiến" xa hơn một
vòng cập nhật giá trị đơn lẻ của Value Iteration. Con số 1.376 vòng của Value Iteration
thực ra gần như không phụ thuộc vào số state — nó được quyết định chủ yếu bởi tốc độ co
của phép lặp giá trị, tức bởi `γ` và `θ`.

**Phương pháp nào tốn tài nguyên hơn?**
Theo **thời gian chạy thực tế**, Policy Iteration chậm hơn gần gấp đôi (17s so với 9s).
Nguyên nhân: bên trong mỗi vòng cải thiện còn một vòng lặp con (policy evaluation) phải
tự nó lặp đến hội tụ — tổng số phép tính cộng dồn của Policy Iteration lớn hơn Value
Iteration dù số vòng ngoài ít hơn nhiều. Đây là đánh đổi kinh điển giữa hai thuật toán,
không có thuật toán nào thắng tuyệt đối trên mọi tiêu chí.

## 4.5 — So sánh DP với Random Agent

Đánh giá cả 3 cách trên CartPole-v1 thật (không phải trên MDP ước lượng), cùng 100
episodes, cùng seed 123:

| Phương pháp | Return trung bình | Độ lệch chuẩn |
|---|---:|---:|
| Random Agent | 21,75 | 10,55 |
| Value Iteration | 185,14 | 65,52 |
| Policy Iteration | 185,14 | 65,52 |

Biểu đồ: `results/plots/cartpole_policy_comparison.png`.

**Nhận xét quan trọng — Value Iteration và Policy Iteration cho kết quả giống hệt nhau.**
Không phải trùng hợp — đây là phép kiểm tra tính đúng của code: cả hai cùng giải chính
xác **một** MDP (ước lượng) giống nhau, nên về lý thuyết phải hội tụ về cùng policy tối
ưu (hoặc các policy tối ưu tương đương). Nếu hai kết quả khác biệt lớn, đó là dấu hiệu
lỗi cài đặt ở một trong hai hàm — không phải "thuật toán nào tốt hơn".

**So với Random Agent**, policy học được từ DP cải thiện gấp **~8,5 lần** return trung
bình, dù model chỉ quan sát được **3,17%** số cặp (state, action) có thể có. Điều này cho
thấy: dùng bins mịn hơn (đặc biệt ở góc thanh và vận tốc góc — hai chiều ảnh hưởng trực
tiếp đến việc thanh có rơi hay không) giúp policy chính xác hơn nhiều, dù đồng thời làm
loãng độ phủ dữ liệu trên mỗi state — đúng cái "trade-off giữa độ chính xác và chi phí
tính toán" mà đề bài hỏi ở mục 4.2.

**Giả định cần nêu rõ khi bảo vệ (không phải kết luận tuyệt đối):**
- Con số "gấp 8,5 lần" phụ thuộc vào seed, số episodes thu thập dữ liệu, và số bins —
  đổi một trong ba yếu tố này có thể đổi tỉ lệ cải thiện.
- Độ lệch chuẩn của VI/PI (65,52) cao hơn hẳn Random Agent (10,55) — policy học được
  không ổn định đều giữa các episode, nhiều khả năng do rơi vào đúng những state chưa
  được model quan sát tốt (chỉ 3,17% được quan sát).

## Mục 5 — Phân tích bản chất thuật toán

**DP có cần environment model không?**
Có. Value Iteration và Policy Iteration là phương pháp *model-based*: công thức
`V(s) = max_a [R(s,a) + γ·Σ_s' P(s'|s,a)·V(s')]` cần `P` và `R` tường minh để tính kỳ
vọng. Không có model thì không tính được vế phải — đây là lý do bắt buộc phải ước lượng
model trước (mục 4.3).

**Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?**
Vì Gymnasium chỉ đưa ra một simulator (hộp đen: cho state + action, trả về state kế
tiếp), không đưa công thức xác suất `P(s'|s,a)` tường minh. Nhóm phải tự suy ra xác suất
này bằng tần suất đếm được từ dữ liệu quan sát.

**Nếu state space rất lớn (ví dụ 100.000 trạng thái) thì DP còn khả thi không?**
Về lý thuyết vẫn chạy được, nhưng chi phí tăng theo `|S| × |A|` mỗi vòng lặp — và nhóm
đã **đo được trực tiếp** điều này: khi bins tăng từ `[6,6,6,6]` (1.296 state) lên
`[6,6,12,12]` (5.184 state, gấp 4 lần), thời gian chạy Value Iteration cũng tăng từ
~2–3 giây lên ~9 giây. Nếu `|S|` tăng tiếp lên 100.000 (gấp ~19 lần nữa), DP dạng bảng
tra cứu (tabular) sẽ không còn thực tế — đây là "curse of dimensionality", lý do các
phương pháp thực tế (Deep RL) dùng hàm xấp xỉ (neural network) thay vì bảng tra cứu.

**Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?**
Công thức Bellman cần duyệt qua toàn bộ tập trạng thái để cập nhật từng trạng thái một.
Với state liên tục (vô hạn giá trị), không thể liệt kê hết — phải rời rạc hóa trước, đổi
lấy độ chính xác lấy khả năng áp dụng DP. Bins càng mịn thì càng chính xác (185 vs 55,7
ở phiên bản bins thô hơn) nhưng càng tốn chi phí tính toán.

**Ưu điểm và nhược điểm lớn nhất của model-based DP là gì?**
- *Ưu điểm*: nếu model đúng, DP đảm bảo tìm được policy tối ưu về mặt lý thuyết, và sau
  khi có model thì không cần tương tác thêm với môi trường thật để tính policy.
- *Nhược điểm*: chất lượng policy phụ thuộc hoàn toàn vào độ chính xác model. Ở đây model
  chỉ quan sát được 3,17% số cặp (state, action) — ở vùng chưa quan sát, model chỉ là
  giả định kỹ thuật (self-loop, reward 0) chứ không phản ánh động lực học thật.
