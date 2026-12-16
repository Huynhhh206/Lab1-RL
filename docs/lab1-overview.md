# LAB 1 OVERVIEW — REINFORCEMENT LEARNING

## 1. Agent–Environment

Agent nhận observation từ Environment, chọn action, sau đó nhận reward và observation tiếp theo. Chu trình lặp lại cho đến khi episode kết thúc.

## 2. State, Action, Reward, Episode

- **State/Observation:** thông tin mô tả tình trạng hiện tại mà agent quan sát.
- **Action:** hành động agent có thể chọn.
- **Reward:** tín hiệu phản hồi từ môi trường.
- **Episode:** một lượt tương tác từ reset đến khi kết thúc.
- **Policy:** quy tắc chọn action dựa trên state.

## 3. Môi trường Gymnasium

### CartPole-v1
- Observation có 4 chiều liên tục: vị trí xe, vận tốc xe, góc thanh và vận tốc góc.
- Action có 2 lựa chọn: đẩy trái hoặc phải.
- Reward +1 cho mỗi bước tồn tại.
- Kết thúc khi thanh rơi/xe vượt giới hạn hoặc đạt time limit.

### MountainCar-v0
- Observation có 2 chiều liên tục: vị trí và vận tốc xe.
- Action có 3 lựa chọn: đẩy trái, không đẩy, đẩy phải.
- Reward -1 mỗi bước cho đến khi đạt mục tiêu.
- Kết thúc khi xe đến đích hoặc hết time limit.

## 4. Random Agent

Random Agent lấy action ngẫu nhiên từ action space. Agent này không học từ kinh nghiệm; learning curve là baseline và không được kỳ vọng tăng đều. Mã mẫu lưu transitions để dùng ở bước model estimation.

## 5. MDP và Dynamic Programming

MDP gồm state, action, xác suất chuyển trạng thái, reward và discount factor. Value Iteration và Policy Iteration cần mô hình MDP hữu hạn. Vì observation của hai môi trường liên tục, nhóm rời rạc hóa state trước khi ước lượng transition probability và reward từ dữ liệu.

## 6. Giới hạn cần nêu trong báo cáo

- Kết quả phụ thuộc số bins và cách chọn khoảng giá trị.
- Random Agent có thể không thăm đủ các state-action pair.
- Cặp state-action chưa được quan sát trong code mẫu được gán self-loop, reward 0. Đây là giả định để thuật toán chạy được, không phải transition đã quan sát.
- `truncated` được xem như kết thúc episode khi ước lượng MDP; đây là xấp xỉ episodic, không mô hình hóa riêng time-limit.
- Policy phải được đánh giá lại trên environment gốc để tránh chỉ báo cáo hiệu quả trên MDP ước lượng.
