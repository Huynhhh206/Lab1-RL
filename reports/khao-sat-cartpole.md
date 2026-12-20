# Khảo sát CartPole-v1

Chạy: `python -m src.envs.explore_cartpole`

Chạy thử 1 episode với action ngẫu nhiên (seed 42) được 30 bước, dừng do thanh nghiêng quá 12 độ.

1. Observation có bao nhiêu chiều?

Có 4 chiều: vị trí xe, vận tốc xe, góc của thanh, vận tốc góc của thanh.

2. State space là liên tục hay rời rạc?

Liên tục, vì cả 4 giá trị trên đều là số thực.

3. Action space là rời rạc hay liên tục?

Rời rạc, chỉ có 2 action: 0 là đẩy xe sang trái, 1 là đẩy xe sang phải.

4. Reward được tính như thế nào?

Mỗi bước được +1, kể cả bước cuối. Giữ thanh được bao nhiêu bước thì tổng reward bấy nhiêu, nhiều nhất là 500.

5. Khi nào episode kết thúc?

- Thanh nghiêng quá 12 độ (terminated)
- Xe chạy ra ngoài khoảng -2.4 đến 2.4 (terminated)
- Đủ 500 bước (truncated)
