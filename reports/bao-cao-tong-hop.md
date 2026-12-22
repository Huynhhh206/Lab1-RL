# Báo cáo tổng hợp Lab 1 — Reinforcement Learning cơ bản

*File này được sinh tự động bởi `python -m src.utils.generate_report` từ các file trong `results/`. Không sửa tay: hãy chạy lại pipeline (`python -m src.run_experiments`) rồi sinh lại báo cáo.*

Môi trường: **CartPole-v1** và **MountainCar-v0** (Gymnasium). Quy trình: Random Agent → rời rạc hóa state → ước lượng MDP (`P_hat`, `R_hat`) → Value Iteration / Policy Iteration → đánh giá trên môi trường gốc.

## 1. Thiết lập thí nghiệm

Toàn bộ tham số dưới đây được đọc từ `results/data/*.json` để thí nghiệm tái lập được (tổng hợp đầy đủ hơn trong `results/data/experiment_summary.json`).

| Môi trường | Seed dữ liệu | Số episode | Số transition | Bins | Số state | γ | θ | Đánh giá (episode / seed) |
|---|---|---|---|---|---|---|---|---|
| CartPole-v1 | 42 | 100 | 2.549 | [6, 6, 12, 12] | 5.184 | 0,99 | 1e-06 | - |
| MountainCar-v0 | 42 | 100 | 20.000 | [20, 20] | 400 | 0,99 | 1e-06 | - |

Quy tắc seed: episode thứ *i* của Random Agent dùng `seed + i`; khi đánh giá, episode thứ *i* dùng `env.reset(seed=eval_seed + i)` và (với Random Agent) `action_space.seed(eval_seed + i)`, nên mọi so sánh dùng đúng các trạng thái khởi tạo giống nhau.

## 2. Khảo sát môi trường (5 câu hỏi mục 2)

### CartPole-v1

1. **Observation có bao nhiêu chiều?** 4 chiều: vị trí xe, vận tốc xe, góc thanh, vận tốc góc của thanh.
2. **State space liên tục hay rời rạc?** Liên tục (`Box`, số thực). Vị trí xe nằm trong [−4,8; 4,8], góc thanh trong khoảng ±0,418 rad (≈ ±24°); hai vận tốc không bị chặn (−∞, +∞) nên khi rời rạc hóa phải tự chọn khoảng và cắt (clip) giá trị ngoài khoảng.
3. **Action space rời rạc hay liên tục?** Rời rạc, `Discrete(2)`: 0 = đẩy xe sang trái, 1 = đẩy xe sang phải.
4. **Reward được tính thế nào?** +1 cho mỗi bước, kể cả bước kết thúc. Return của một episode bằng số bước sống sót, tối đa 500.
5. **Khi nào episode kết thúc?** `terminated` khi góc thanh lệch quá ±12° (≈ 0,2095 rad) hoặc xe ra ngoài ±2,4; `truncated` khi đủ 500 bước.

### MountainCar-v0

1. **Observation có bao nhiêu chiều?** 2 chiều: vị trí xe (−1,2 đến 0,6) và vận tốc xe (−0,07 đến 0,07).
2. **State space liên tục hay rời rạc?** Liên tục (`Box`, số thực).
3. **Action space rời rạc hay liên tục?** Rời rạc, `Discrete(3)`: 0 = đẩy trái, 1 = không đẩy, 2 = đẩy phải.
4. **Reward được tính thế nào?** −1 cho mỗi bước cho tới khi kết thúc, nên return = −(số bước) và nằm trong [−200, −1]. Reward không cho biết hướng đi đúng, chỉ phạt thời gian.
5. **Khi nào episode kết thúc?** `terminated` khi vị trí ≥ 0,5 (và vận tốc ≥ 0); `truncated` khi đạt 200 bước mà chưa tới đích.

## 3. Random Agent (4 câu hỏi mục 3)

### CartPole-v1

| Số episode | Return TB | Std | Median | Min | Max | Độ dài TB | terminated | truncated |
|---|---|---|---|---|---|---|---|---|
| 100 | 25,49 | 14,57 | 20,50 | 9,0 | 93,0 | 25,49 | 100 | 0 |

![Learning curve CartPole-v1](../results/plots/cartpole_random_learning_curve.png)

1. **Reward trung bình của Random Agent là bao nhiêu?** 25,49 ± 14,57 (median 20,50, min 9,0, max 93,0) trên 100 episode, seed 42.
2. **Có xu hướng tăng theo thời gian không?** Không (chênh lệch giữa hai nửa nằm trong sai số thống kê): trung bình nửa đầu 26,52, nửa sau 24,46, hệ số góc tuyến tính -0,0459 return/episode. Agent không học nên mọi dao động giữa các episode đều do ngẫu nhiên.
3. **Random Agent có hội tụ không?** Không hội tụ về một policy tốt: agent không cập nhật gì từ kinh nghiệm. Trung bình tích lũy có thể ổn định dần theo luật số lớn, nhưng đó chỉ là hội tụ thống kê của một phân phối cố định.
4. **Vì sao cần một policy học được?** Để giữ thanh thăng bằng cần chọn hướng đẩy dựa trên trạng thái (góc, vận tốc góc...). Hành động ngẫu nhiên chỉ giữ được trung bình 25,49 bước trên tối đa 500, và 100/100 episode kết thúc vì thanh/xe vượt giới hạn.

### MountainCar-v0

| Số episode | Return TB | Std | Median | Min | Max | Độ dài TB | terminated | truncated |
|---|---|---|---|---|---|---|---|---|
| 100 | -200,00 | 0,00 | -200,00 | -200,0 | -200,0 | 200,00 | 0 | 100 |

![Learning curve MountainCar-v0](../results/plots/mountaincar_random_learning_curve.png)

1. **Reward trung bình của Random Agent là bao nhiêu?** -200,00 ± 0,00 (median -200,00, min -200,0, max -200,0) trên 100 episode, seed 42.
2. **Có xu hướng tăng theo thời gian không?** Không (return gần như không đổi giữa các episode): trung bình nửa đầu -200,00, nửa sau -200,00, hệ số góc 0,0000. Mọi episode đều chạm giới hạn 200 bước nên return luôn bằng −200 (độ lệch chuẩn bằng 0), learning curve là đường phẳng.
3. **Random Agent có hội tụ không?** Không có gì để hội tụ: agent không học, và vì không episode nào tới đích (0/100 `terminated`) nên return không thể cải thiện.
4. **Vì sao cần một policy học được?** Xe không đủ lực leo thẳng lên dốc phải; muốn tới đích phải lắc qua lại để tích động năng, tức là phối hợp action theo vị trí và vận tốc. Hành động ngẫu nhiên gần như triệt tiêu lẫn nhau nên xe quanh quẩn dưới đáy thung lũng.

## 4. Rời rạc hóa và MDP ước lượng

Rời rạc hóa: chia đều (`linspace`) từng chiều thành số bin cố định, giá trị ngoài khoảng bị cắt về biên; state index là chỉ số phẳng của tổ hợp các bin. `P_hat(s'|s,a)` = tần suất chuyển trạng thái, `R_hat(s,a)` = reward trung bình quan sát được. Hai giả định kỹ thuật cần nêu khi bảo vệ:

- cặp (state, action) chưa quan sát được gán self-loop với reward 0 — đây là giả định, không phải dữ liệu thật;
- `truncated` được coi như terminal (xấp xỉ episodic, không mô hình hóa riêng giới hạn thời gian).

| Môi trường | Bins | Số state | Số action | Số mẫu | Cặp (s,a) quan sát / tổng | % coverage (s,a) | State được ghé thăm | Cặp chưa quan sát |
|---|---|---|---|---|---|---|---|---|
| CartPole-v1 | [6, 6, 12, 12] | 5.184 | 2 | 2.549 | 217 / 10.368 | **2,09%** | 122 / 5.184 (2,35%) | 10.151 |
| MountainCar-v0 | [20, 20] | 400 | 3 | 20.000 | 134 / 1.200 | **11,17%** | 46 / 400 (11,50%) | 1.066 |

Độ bao phủ theo từng action:

| Môi trường | Action | Số mẫu | State có quan sát | Coverage |
|---|---|---|---|---|
| CartPole-v1 | 0 | 1.256 | 110 / 5.184 | 2,12% |
| CartPole-v1 | 1 | 1.293 | 107 / 5.184 | 2,06% |
| MountainCar-v0 | 0 | 6.618 | 44 / 400 | 11,00% |
| MountainCar-v0 | 1 | 6.655 | 46 / 400 | 11,50% |
| MountainCar-v0 | 2 | 6.727 | 44 / 400 | 11,00% |

Danh sách đầy đủ số mẫu của từng cặp (state, action), gồm cả cặp chưa quan sát, nằm trong `results/data/<env>_state_action_counts.csv`; danh sách state quan sát / không quan sát nằm trong `results/data/<env>_mdp_stats.json`.

- **CartPole-v1**: mỗi cặp đã quan sát có trung vị 5 mẫu (nhỏ nhất 1, lớn nhất 83); 42 cặp chỉ có đúng 1 mẫu, nên `P_hat` ở các cặp này có phương sai rất lớn.
- **MountainCar-v0**: mỗi cặp đã quan sát có trung vị 38 mẫu (nhỏ nhất 1, lớn nhất 1.021); 6 cặp chỉ có đúng 1 mẫu, nên `P_hat` ở các cặp này có phương sai rất lớn.

## 5. Dynamic Programming: Value Iteration và Policy Iteration

| Môi trường | Thuật toán | Số vòng lặp | Delta cuối | Tổng lượt quét đánh giá policy | Thời gian chạy |
|---|---|---|---|---|---|
| CartPole-v1 | Value Iteration | 1.376 vòng cập nhật | 9,96e-07 | - | 11,24 s |
| CartPole-v1 | Policy Iteration | 6 vòng cải thiện | 6,41e-07 | 3.952 | 14,10 s |
| MountainCar-v0 | Value Iteration | 416 vòng cập nhật | 9,79e-07 | - | 0,30 s |
| MountainCar-v0 | Policy Iteration | 4 vòng cải thiện | 9,68e-07 | 3.813 | 1,43 s |

- **CartPole-v1** (γ = 0,99, θ = 1e-06): theo số vòng lặp, Policy Iteration hội tụ nhanh hơn (1.376 vòng VI so với 6 vòng PI); theo thời gian chạy thực tế, Value Iteration nhanh hơn (11,24 s so với 14,10 s). Mỗi vòng của PI chứa một vòng đánh giá policy bên trong (tổng 3.952 lượt quét toàn bộ state), nên số vòng ngoài ít không đồng nghĩa với chi phí thấp hơn. Hai policy trùng nhau ở 99,63% state; 19 state còn lại có hai action chênh Q tối đa 1,49e-06, tức là hòa theo sai số hội tụ θ, cả hai lựa chọn đều tối ưu.
- **MountainCar-v0** (γ = 0,99, θ = 1e-06): theo số vòng lặp, Policy Iteration hội tụ nhanh hơn (416 vòng VI so với 4 vòng PI); theo thời gian chạy thực tế, Value Iteration nhanh hơn (0,30 s so với 1,43 s). Mỗi vòng của PI chứa một vòng đánh giá policy bên trong (tổng 3.813 lượt quét toàn bộ state), nên số vòng ngoài ít không đồng nghĩa với chi phí thấp hơn. Hai policy trùng nhau trên cả 400 state.

![VI cartpole](../results/plots/cartpole_value_iteration_convergence.png) ![PI cartpole](../results/plots/cartpole_policy_iteration_convergence.png)
![VI mountaincar](../results/plots/mountaincar_value_iteration_convergence.png) ![PI mountaincar](../results/plots/mountaincar_policy_iteration_convergence.png)

Chi tiết kỹ thuật: khi hai action có Q chênh nhau dưới `1e-9` (nhiễu dấu phẩy động) mã hiện tại xem là hòa và giữ action đang dùng (PI) hoặc chọn action chỉ số nhỏ (VI). Nếu dùng `argmax` thuần thì Policy Iteration lật action liên tục giữa các cặp hòa và cần hàng trăm vòng thay vì vài vòng (đã đo: 368 vòng so với 6 vòng trên MDP CartPole 100 episode, seed 42).

## 6. So sánh DP với Random Agent trên môi trường gốc

> **Chưa có kết quả đánh giá trên môi trường gốc cho: CartPole-v1, MountainCar-v0.** Bước này cần thư viện `gymnasium`. Chạy `python -m src.run_experiments --skip-collect` (hoặc từng lệnh trong mục 4 của README) rồi chạy lại `python -m src.utils.generate_report` để bảng trên được điền số liệu thật.

## 7. Phân tích, hạn chế và kết luận

### CartPole-v1

- Dữ liệu thu từ Random Agent chỉ phủ 2,09% số cặp (state, action) (217/10.368). Random Agent hiếm khi đi xa khỏi trạng thái cân bằng nên MDP chỉ đáng tin quanh vùng đó.
- Với cặp chưa quan sát, mô hình giả định self-loop reward 0, thấp hơn reward +1 của cặp quan sát được mà vẫn sống; do đó DP có xu hướng ưu tiên các cặp đã thấy là an toàn. Policy ở 5.062 state chưa từng ghé thăm chỉ là kết quả hòa mặc định và không mang thông tin.

### MountainCar-v0

- Trong 100 episode của Random Agent có 0 episode tới đích. Mọi cặp (state, action) quan sát được đều có `R_hat = −1` và không có transition `terminated` nào.
- Hệ quả: các cặp chưa quan sát có reward giả định 0, **cao hơn** reward −1 của mọi cặp đã quan sát, nên MDP ước lượng *lạc quan* về vùng chưa biết. Giá trị lớn nhất của V là 0,00; V = 0 chỉ xuất hiện ở 358 state có ít nhất một action chưa quan sát (không state nào quan sát đầy đủ các action mà đạt V = 0), nên DP bị hút về phía vùng chưa biết thay vì tìm đường tới đích. Đây là hạn chế của phương pháp (dữ liệu không chứa tín hiệu thành công), không phải lỗi cài đặt.

### Kết luận chung

- Value Iteration và Policy Iteration giải cùng một MDP ước lượng nên cho policy tương đương (khác nhau nhiều nhất ở các cặp hòa); đây vừa là kiểm tra tính đúng đắn của cài đặt vừa cho thấy chất lượng policy bị chặn bởi chất lượng mô hình, không phải bởi thuật toán.
- DP dạng bảng cần mô hình tường minh và rời rạc hóa; chi phí mỗi vòng tăng theo |S|×|A|, và số bin tăng làm số state tăng theo tích các chiều (CartPole: 6×6×12×12) trong khi độ bao phủ dữ liệu loãng đi.
- Muốn cải thiện: thu thêm dữ liệu (nhiều episode hơn, hoặc dùng policy khám phá thay vì ngẫu nhiên thuần), thử số bin khác (`model_estimation --bins ...`), và với MountainCar cần dữ liệu có chứa thành công (hoặc cách xử lý cặp chưa quan sát bi quan thay vì lạc quan) trước khi DP có ý nghĩa.
- Kết quả luôn phải được đánh giá lại trên môi trường gốc; giá trị V trong MDP ước lượng không phản ánh return thật.
