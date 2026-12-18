1. Observation có bao nhiêu chiều?
Có 2 chiều:
- Chiều 1: Vị trí xe (Position).
- Chiều 2: Vận tốc xe (Velocity).
2. State space là liên tục hay rời rạc?
Là liên tục (Continuous) vì vị trí và vận tốc có thể nhận nhiều giá trị thực trong một khoảng xác định.
3. Action space là rời rạc hay liên tục?
Là rời rạc (Discrete), gồm 3 hành động:
- 0: Đẩy sang trái.
- 1: Không tác động.
- 2: Đẩy sang phải.
4. Reward được tính như thế nào?
Mỗi bước đi, môi trường trả về -1 điểm, bất kể hành động nào.

Tổng reward của episode:
\[
R = -1 \times \text{số bước thực hiện}
\]

Vì vậy, episode càng kết thúc sớm thì tổng reward càng cao (ít âm hơn).
5. Khi nào episode kết thúc?
Episode kết thúc khi xảy ra một trong hai điều kiện:
- Terminated: Xe đạt vị trí mục tiêu (position ≥ 0.5) và vận tốc đạt yêu cầu (velocity ≥ 0.0).
- Truncated: Episode đạt giới hạn tối đa 200 bước mà chưa hoàn thành mục tiêu.