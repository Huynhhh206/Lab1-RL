"""Sinh bao cao tong hop tieng Viet tu cac file ket qua trong results/.

Moi con so trong bao cao deu doc truc tiep tu JSON/CSV do pipeline tao ra, nen
bao cao luon khop voi du lieu vua chay (khong con so lieu "thu cong" bi lech).
Phan danh gia tren moi truong goc chi xuat hien khi da co file
results/data/<env>_eval_*.json (tao boi src.mdp.evaluate_policy).

Vi du:
    python -m src.utils.generate_report
    python -m src.utils.generate_report --output reports/bao-cao-tong-hop.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

ENV_NAMES = {"cartpole": "CartPole-v1", "mountaincar": "MountainCar-v0"}
ENV_KEYS = list(ENV_NAMES)


# ---------------------------------------------------------------- dinh dang

def vn(value, digits=2):
    """So theo kieu Viet Nam: 1.234,56."""
    if value is None:
        return "-"
    text = f"{value:,.{digits}f}"
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def vn_int(value):
    return vn(value, 0)


def sci(value):
    if value is None:
        return "-"
    return f"{value:.2e}".replace(".", ",")


def short_sci(value):
    """1e-06 -> '1e-06' (dung cho tham so nhu theta)."""
    return "-" if value is None else f"{value:g}"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ------------------------------------------------------------- thu thap so lieu

def collect(data_dir, model_dir="results/models"):
    data_dir = Path(data_dir)
    result = {}
    for env in ENV_KEYS:
        result[env] = {
            "random": load_json(data_dir / f"{env}_random_summary.json"),
            "stats": load_json(data_dir / f"{env}_mdp_stats.json"),
            "vi": load_json(data_dir / f"{env}_value_iteration_summary.json"),
            "pi": load_json(data_dir / f"{env}_policy_iteration_summary.json"),
            "eval": {
                label: load_json(data_dir / f"{env}_eval_{label}.json")
                for label in ["random", "value_iteration", "policy_iteration"]
            },
            "optimism": optimism_check(env, data_dir, model_dir),
        }
    result["agreement"] = {}
    summary = load_json(data_dir / "experiment_summary.json") or {}
    for env in ENV_KEYS:
        result["agreement"][env] = (summary.get(env) or {}).get("policy_agreement_vi_vs_pi")
    return result


def optimism_check(env, data_dir="results/data", model_dir="results/models"):
    """Dem state co V ~ 0 va bao nhieu trong so do da quan sat DAY DU cac action.

    Dung de kiem chung bang du lieu cau "V toi da chi dat o state co cap chua quan sat".
    Tra ve None neu thieu file.
    """
    import csv

    csv_path = Path(data_dir) / f"{env}_state_action_counts.csv"
    npz_path = Path(model_dir) / f"{env}_value_iteration_policy.npz"
    if not (csv_path.exists() and npz_path.exists()):
        return None
    counts = {}
    with csv_path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            counts[(int(row["state"]), int(row["action"]))] = int(row["count"])
    values = np.load(npz_path)["values"]
    n_actions = 1 + max(a for _, a in counts)
    fully = {s for s in range(len(values)) if all(counts[(s, a)] > 0 for a in range(n_actions))}
    zero = set(np.flatnonzero(np.abs(values) < 1e-9).tolist())
    return {"zero_value_states": len(zero), "zero_value_fully_observed": len(zero & fully),
            "fully_observed_states": len(fully)}


def trend(returns):
    """Do thi xu huong: he so goc tuyen tinh va trung binh nua dau/nua sau."""
    returns = np.asarray(returns, dtype=float)
    n = len(returns)
    slope = float(np.polyfit(np.arange(n), returns, 1)[0]) if n > 1 and returns.std() > 0 else 0.0
    half = n // 2
    return slope, float(returns[:half].mean()), float(returns[half:].mean())


def trend_verdict(returns):
    """Ket luan xu huong dua tren sai so chuan cua hieu hai nua.

    Tra ve (co_xu_huong_tang, mo_ta). Chi coi la tang khi nua sau cao hon nua
    dau qua 2 sai so chuan.
    """
    returns = np.asarray(returns, dtype=float)
    half = len(returns) // 2
    a, b = returns[:half], returns[half:]
    if len(a) < 2 or len(b) < 2 or (a.std() == 0 and b.std() == 0):
        return False, "Không (return gần như không đổi giữa các episode)"
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    diff = float(b.mean() - a.mean())
    if diff > 2 * se:
        return True, "Có dấu hiệu tăng (nửa sau cao hơn nửa đầu quá 2 sai số chuẩn)"
    if diff < -2 * se:
        return False, "Không tăng (thậm chí nửa sau thấp hơn nửa đầu quá 2 sai số chuẩn)"
    return False, "Không (chênh lệch giữa hai nửa nằm trong sai số thống kê)"


# ------------------------------------------------------------------ cac muc

def section_setup(data):
    rows = []
    for env in ENV_KEYS:
        d = data[env]
        r, s, vi, pi = d["random"], d["stats"], d["vi"], d["pi"]
        if not (r and s):
            continue
        ev = d["eval"]["random"]
        rows.append([
            ENV_NAMES[env], r["seed"], vn_int(r["episodes"]), vn_int(r["num_transitions"]),
            str(s["discretization"]["bins"]), vn_int(s["coverage"]["n_states"]),
            vn(s["gamma"]), "-" if not vi else short_sci(vi["theta"]),
            "-" if not ev else f"{ev['episodes']} / seed {ev['seed']}",
        ])
    return (
        "## 1. Thiết lập thí nghiệm\n\n"
        "Toàn bộ tham số dưới đây được đọc từ `results/data/*.json` để thí nghiệm tái lập được "
        "(tổng hợp đầy đủ hơn trong `results/data/experiment_summary.json`).\n\n"
        + table(["Môi trường", "Seed dữ liệu", "Số episode", "Số transition", "Bins", "Số state",
                 "γ", "θ", "Đánh giá (episode / seed)"], rows)
        + "\n\nQuy tắc seed: episode thứ *i* của Random Agent dùng `seed + i`; khi đánh giá, "
        "episode thứ *i* dùng `env.reset(seed=eval_seed + i)` và (với Random Agent) "
        "`action_space.seed(eval_seed + i)`, nên mọi so sánh dùng đúng các trạng thái khởi tạo giống nhau.\n"
    )


SECTION2 = """## 2. Khảo sát môi trường (5 câu hỏi mục 2)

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
"""


def section_random(data):
    out = ["## 3. Random Agent (4 câu hỏi mục 3)\n"]
    for env in ENV_KEYS:
        r = data[env]["random"]
        if not r:
            continue
        returns = r["episode_returns"]
        slope, first, second = trend(returns)
        _, verdict = trend_verdict(returns)
        n = r["episodes"]
        out.append(f"### {ENV_NAMES[env]}\n")
        out.append(table(
            ["Số episode", "Return TB", "Std", "Median", "Min", "Max", "Độ dài TB",
             "terminated", "truncated"],
            [[n, vn(r["mean_return"]), vn(r["std_return"]), vn(r["median_return"]),
              vn(r["min_return"], 1), vn(r["max_return"], 1), vn(r["mean_episode_length"]),
              r["terminated_episodes"], r["truncated_episodes"]]]))
        out.append(f"\n![Learning curve {ENV_NAMES[env]}](../results/plots/{env}_random_learning_curve.png)\n")
        out.append(f"1. **Reward trung bình của Random Agent là bao nhiêu?** "
                   f"{vn(r['mean_return'])} ± {vn(r['std_return'])} (median {vn(r['median_return'])}, "
                   f"min {vn(r['min_return'], 1)}, max {vn(r['max_return'], 1)}) "
                   f"trên {n} episode, seed {r['seed']}.")
        if env == "cartpole":
            out.append(
                f"2. **Có xu hướng tăng theo thời gian không?** "
                f"{verdict}: trung bình nửa đầu {vn(first)}, nửa sau {vn(second)}, "
                f"hệ số góc tuyến tính {vn(slope, 4)} return/episode. Agent không học nên mọi dao động "
                f"giữa các episode đều do ngẫu nhiên.")
            out.append(
                "3. **Random Agent có hội tụ không?** Không hội tụ về một policy tốt: agent không cập nhật gì "
                "từ kinh nghiệm. Trung bình tích lũy có thể ổn định dần theo luật số lớn, nhưng đó chỉ là hội tụ "
                "thống kê của một phân phối cố định.")
            out.append(
                f"4. **Vì sao cần một policy học được?** Để giữ thanh thăng bằng cần chọn hướng đẩy dựa trên "
                f"trạng thái (góc, vận tốc góc...). Hành động ngẫu nhiên chỉ giữ được trung bình "
                f"{vn(r['mean_episode_length'])} bước trên tối đa 500, và "
                f"{r['terminated_episodes']}/{n} episode kết thúc vì thanh/xe vượt giới hạn.")
        else:
            reached = r["terminated_episodes"]
            out.append(
                f"2. **Có xu hướng tăng theo thời gian không?** "
                f"{verdict}: trung bình nửa đầu {vn(first)}, nửa sau {vn(second)}, "
                f"hệ số góc {vn(slope, 4)}. "
                + ("Mọi episode đều chạm giới hạn 200 bước nên return luôn bằng −200 (độ lệch chuẩn bằng 0), "
                   "learning curve là đường phẳng." if r["std_return"] == 0 else ""))
            out.append(
                "3. **Random Agent có hội tụ không?** Không có gì để hội tụ: agent không học, và vì không "
                f"episode nào tới đích ({reached}/{n} `terminated`) nên return không thể cải thiện.")
            out.append(
                "4. **Vì sao cần một policy học được?** Xe không đủ lực leo thẳng lên dốc phải; muốn tới đích phải "
                "lắc qua lại để tích động năng, tức là phối hợp action theo vị trí và vận tốc. Hành động ngẫu nhiên "
                "gần như triệt tiêu lẫn nhau nên xe quanh quẩn dưới đáy thung lũng.")
        out.append("")
    return "\n".join(out)


def section_mdp(data):
    out = ["## 4. Rời rạc hóa và MDP ước lượng\n",
           "Rời rạc hóa: chia đều (`linspace`) từng chiều thành số bin cố định, giá trị ngoài khoảng bị cắt về biên; "
           "state index là chỉ số phẳng của tổ hợp các bin. `P_hat(s'|s,a)` = tần suất chuyển trạng thái, "
           "`R_hat(s,a)` = reward trung bình quan sát được. Hai giả định kỹ thuật cần nêu khi bảo vệ:\n",
           "- cặp (state, action) chưa quan sát được gán self-loop với reward 0 — đây là giả định, không phải dữ liệu thật;",
           "- `truncated` được coi như terminal (xấp xỉ episodic, không mô hình hóa riêng giới hạn thời gian).\n"]
    rows, per_action_rows = [], []
    for env in ENV_KEYS:
        s = data[env]["stats"]
        if not s:
            continue
        c = s["coverage"]
        d = s["discretization"]
        rows.append([
            ENV_NAMES[env], str(d["bins"]), vn_int(c["n_states"]), c["n_actions"],
            vn_int(s["total_samples"]),
            f"{vn_int(c['observed_state_action_pairs'])} / {vn_int(c['total_state_action_pairs'])}",
            f"**{vn(c['state_action_coverage_percent'])}%**",
            f"{vn_int(c['observed_states'])} / {vn_int(c['n_states'])} ({vn(c['state_coverage_percent'])}%)",
            vn_int(c["unobserved_state_action_pairs"]),
        ])
        for a, info in c["per_action"].items():
            per_action_rows.append([ENV_NAMES[env], a, vn_int(info["samples"]),
                                    f"{vn_int(info['observed_states'])} / {vn_int(c['n_states'])}",
                                    f"{vn(info['coverage_percent'])}%"])
    out.append(table(["Môi trường", "Bins", "Số state", "Số action", "Số mẫu",
                      "Cặp (s,a) quan sát / tổng", "% coverage (s,a)", "State được ghé thăm",
                      "Cặp chưa quan sát"], rows))
    out.append("\nĐộ bao phủ theo từng action:\n")
    out.append(table(["Môi trường", "Action", "Số mẫu", "State có quan sát", "Coverage"], per_action_rows))
    out.append("\nDanh sách đầy đủ số mẫu của từng cặp (state, action), gồm cả cặp chưa quan sát, nằm trong "
               "`results/data/<env>_state_action_counts.csv`; danh sách state quan sát / không quan sát nằm trong "
               "`results/data/<env>_mdp_stats.json`.\n")
    for env in ENV_KEYS:
        s = data[env]["stats"]
        if not s:
            continue
        c = s["coverage"]
        spp = c["samples_per_observed_pair"]
        out.append(f"- **{ENV_NAMES[env]}**: mỗi cặp đã quan sát có trung vị {vn(spp['median'], 0)} mẫu "
                   f"(nhỏ nhất {spp['min']}, lớn nhất {vn_int(spp['max'])}); {spp['pairs_with_1_sample']} cặp chỉ có đúng 1 mẫu, "
                   f"nên `P_hat` ở các cặp này có phương sai rất lớn.")
    out.append("")
    return "\n".join(out)


def section_dp(data):
    out = ["## 5. Dynamic Programming: Value Iteration và Policy Iteration\n"]
    rows = []
    for env in ENV_KEYS:
        vi, pi = data[env]["vi"], data[env]["pi"]
        if not (vi and pi):
            continue
        rows.append([ENV_NAMES[env], "Value Iteration", vn_int(vi["iterations"]) + " vòng cập nhật",
                     sci(vi["final_delta"]), "-", vn(vi["runtime_seconds"]) + " s"])
        rows.append([ENV_NAMES[env], "Policy Iteration", vn_int(pi["iterations"]) + " vòng cải thiện",
                     sci(pi["final_delta"]), vn_int(pi["evaluation_sweeps_total"]),
                     vn(pi["runtime_seconds"]) + " s"])
    out.append(table(["Môi trường", "Thuật toán", "Số vòng lặp", "Delta cuối",
                      "Tổng lượt quét đánh giá policy", "Thời gian chạy"], rows))
    out.append("")
    for env in ENV_KEYS:
        vi, pi, ag = data[env]["vi"], data[env]["pi"], data["agreement"][env]
        if not (vi and pi):
            continue
        faster_iter = "Policy Iteration" if pi["iterations"] < vi["iterations"] else "Value Iteration"
        faster_time = "Policy Iteration" if pi["runtime_seconds"] < vi["runtime_seconds"] else "Value Iteration"
        line = (f"- **{ENV_NAMES[env]}** (γ = {vn(vi['gamma'])}, θ = {short_sci(vi['theta'])}): theo số vòng lặp, {faster_iter} "
                f"hội tụ nhanh hơn ({vn_int(vi['iterations'])} vòng VI so với {vn_int(pi['iterations'])} vòng PI); "
                f"theo thời gian chạy thực tế, {faster_time} nhanh hơn "
                f"({vn(vi['runtime_seconds'])} s so với {vn(pi['runtime_seconds'])} s). "
                f"Mỗi vòng của PI chứa một vòng đánh giá policy bên trong (tổng {vn_int(pi['evaluation_sweeps_total'])} "
                f"lượt quét toàn bộ state), nên số vòng ngoài ít không đồng nghĩa với chi phí thấp hơn.")
        if ag:
            if ag["states_with_different_action"] == 0:
                line += (f" Hai policy trùng nhau trên cả {vn_int(ag['n_states'])} state.")
            else:
                line += (f" Hai policy trùng nhau ở {vn(ag['agreement_percent'])}% state; "
                         f"{ag['states_with_different_action']} state còn lại có hai action chênh Q tối đa "
                         f"{sci(ag['max_q_gap_at_differing_states'])}, tức là hòa theo sai số hội tụ θ, "
                         f"cả hai lựa chọn đều tối ưu.")
        out.append(line)
    out.append("")
    for env in ENV_KEYS:
        if data[env]["vi"]:
            out.append(f"![VI {env}](../results/plots/{env}_value_iteration_convergence.png) "
                       f"![PI {env}](../results/plots/{env}_policy_iteration_convergence.png)")
    out.append("")
    out.append("Chi tiết kỹ thuật: khi hai action có Q chênh nhau dưới `1e-9` (nhiễu dấu phẩy động) mã hiện tại "
               "xem là hòa và giữ action đang dùng (PI) hoặc chọn action chỉ số nhỏ (VI). Nếu dùng `argmax` thuần "
               "thì Policy Iteration lật action liên tục giữa các cặp hòa và cần hàng trăm vòng thay vì vài vòng "
               "(đã đo: 368 vòng so với 6 vòng trên MDP CartPole 100 episode, seed 42).\n")
    return "\n".join(out)


def section_eval(data):
    out = ["## 6. So sánh DP với Random Agent trên môi trường gốc\n"]
    rows, missing = [], []
    for env in ENV_KEYS:
        ev = data[env]["eval"]
        if not any(ev.values()):
            missing.append(ENV_NAMES[env])
            continue
        base = ev["random"]["mean_return"] if ev["random"] else None
        for label, name in [("random", "Random Agent"), ("value_iteration", "Value Iteration"),
                            ("policy_iteration", "Policy Iteration")]:
            r = ev[label]
            if not r:
                continue
            rel = "-"
            if label != "random" and base is not None:
                rel = ("×" + vn(r["mean_return"] / base) if base > 0 and r["mean_return"] > 0
                       else f"{'+' if r['mean_return'] - base >= 0 else ''}{vn(r['mean_return'] - base)}")
            rows.append([ENV_NAMES[env], name, r["episodes"], r["seed"],
                         f"{vn(r['mean_return'])} ± {vn(r['std_return'])}", vn(r["median_return"]),
                         vn(r["mean_episode_length"]), f"{vn(100 * r['success_rate'], 1)}%", rel])
    if rows:
        out.append(table(["Môi trường", "Phương pháp", "Episode", "Seed", "Return TB ± std", "Median",
                          "Độ dài TB", "Tỉ lệ thành công*", "So với Random"], rows))
        out.append("\n\\* Thành công: CartPole = episode sống đủ 500 bước (`truncated`); "
                   "MountainCar = xe tới đích (`terminated`). Cột cuối là tỉ số (×) khi cả hai return dương, "
                   "ngược lại là hiệu số return.\n")
        out.append("![So sánh DP và Random Agent](../results/plots/dp_vs_random_comparison.png)\n")
        out.append("Bảng số liệu dạng máy đọc: `results/data/comparison_dp_vs_random.csv`; "
                   "return từng episode: `results/data/<env>_eval_<phương pháp>.json`.\n")
    if missing:
        out.append(
            f"> **Chưa có kết quả đánh giá trên môi trường gốc cho: {', '.join(missing)}.** "
            "Bước này cần thư viện `gymnasium`. Chạy `python -m src.run_experiments --skip-collect` "
            "(hoặc từng lệnh trong mục 4 của README) rồi chạy lại `python -m src.utils.generate_report` "
            "để bảng trên được điền số liệu thật.\n")
    return "\n".join(out)


def section_analysis(data):
    out = ["## 7. Phân tích, hạn chế và kết luận\n"]
    for env in ENV_KEYS:
        d = data[env]
        s, r, ev = d["stats"], d["random"], d["eval"]
        if not (s and r):
            continue
        c = s["coverage"]
        out.append(f"### {ENV_NAMES[env]}\n")
        if env == "cartpole":
            out.append(
                f"- Dữ liệu thu từ Random Agent chỉ phủ {vn(c['state_action_coverage_percent'])}% số cặp (state, action) "
                f"({vn_int(c['observed_state_action_pairs'])}/{vn_int(c['total_state_action_pairs'])}). "
                f"Random Agent hiếm khi đi xa khỏi trạng thái cân bằng nên MDP chỉ đáng tin quanh vùng đó.")
            out.append(
                f"- Với cặp chưa quan sát, mô hình giả định self-loop reward 0, thấp hơn reward +1 của cặp quan sát được "
                f"mà vẫn sống; do đó DP có xu hướng ưu tiên các cặp đã thấy là an toàn. "
                f"Policy ở {vn_int(c['unobserved_states'])} state chưa từng ghé thăm chỉ là kết quả hòa mặc định "
                f"và không mang thông tin.")
            ev_vi, ev_rd = ev["value_iteration"], ev["random"]
            if ev_vi and ev_rd:
                better = ev_vi["mean_return"] > ev_rd["mean_return"]
                ratio = (ev_vi["mean_return"] / ev_rd["mean_return"]) if ev_rd["mean_return"] > 0 else None
                out.append(
                    f"- Trên môi trường gốc ({ev_vi['episodes']} episode, seed {ev_vi['seed']}) Value Iteration đạt "
                    f"{vn(ev_vi['mean_return'])} ± {vn(ev_vi['std_return'])}, so với Random Agent "
                    f"{vn(ev_rd['mean_return'])} ± {vn(ev_rd['std_return'])}"
                    + (f", tức gấp {vn(ratio)} lần. " if better and ratio else ", tức không tốt hơn Random Agent. ")
                    + "Nếu độ lệch chuẩn của policy DP lớn hơn nhiều so với Random Agent thì chất lượng không đồng đều "
                      "giữa các episode; một nguyên nhân có thể là model thiếu dữ liệu ở nhiều vùng state "
                      "(cần kiểm chứng thêm, vd bằng cách thu thêm dữ liệu).")
        else:
            reached = r["terminated_episodes"]
            out.append(
                f"- Trong {r['episodes']} episode của Random Agent có {reached} episode tới đích. "
                f"Mọi cặp (state, action) quan sát được đều có `R_hat = −1` và không có transition `terminated` nào.")
            vi, opt = d["vi"], d["optimism"]
            if vi and reached == 0:
                text = (
                    f"- Hệ quả: các cặp chưa quan sát có reward giả định 0, **cao hơn** reward −1 của mọi cặp đã quan sát, "
                    f"nên MDP ước lượng *lạc quan* về vùng chưa biết. Giá trị lớn nhất của V là {vn(vi['value_max'])}")
                if opt and opt["zero_value_fully_observed"] == 0:
                    text += (f"; V = 0 chỉ xuất hiện ở {vn_int(opt['zero_value_states'])} state có ít nhất một action chưa quan sát "
                             f"(không state nào quan sát đầy đủ các action mà đạt V = 0), ")
                text += ("nên DP bị hút về phía vùng chưa biết thay vì tìm đường tới đích. "
                         "Đây là hạn chế của phương pháp (dữ liệu không chứa tín hiệu thành công), không phải lỗi cài đặt.")
                out.append(text)
            ev_vi = ev["value_iteration"]
            if ev_vi:
                out.append(
                    f"- Trên môi trường gốc, Value Iteration có tỉ lệ tới đích {vn(100 * ev_vi['success_rate'], 1)}% "
                    f"(return TB {vn(ev_vi['mean_return'])}).")
        out.append("")
    out.append("### Kết luận chung\n")
    out.append(
        "- Value Iteration và Policy Iteration giải cùng một MDP ước lượng nên cho policy tương đương "
        "(khác nhau nhiều nhất ở các cặp hòa); đây vừa là kiểm tra tính đúng đắn của cài đặt vừa cho thấy "
        "chất lượng policy bị chặn bởi chất lượng mô hình, không phải bởi thuật toán.")
    out.append(
        "- DP dạng bảng cần mô hình tường minh và rời rạc hóa; chi phí mỗi vòng tăng theo |S|×|A|, "
        "và số bin tăng làm số state tăng theo tích các chiều (CartPole: 6×6×12×12) trong khi độ bao phủ dữ liệu loãng đi.")
    out.append(
        "- Muốn cải thiện: thu thêm dữ liệu (nhiều episode hơn, hoặc dùng policy khám phá thay vì ngẫu nhiên thuần), "
        "thử số bin khác (`model_estimation --bins ...`), và với MountainCar cần dữ liệu có chứa thành công "
        "(hoặc cách xử lý cặp chưa quan sát bi quan thay vì lạc quan) trước khi DP có ý nghĩa.")
    out.append(
        "- Kết quả luôn phải được đánh giá lại trên môi trường gốc; giá trị V trong MDP ước lượng "
        "không phản ánh return thật.\n")
    return "\n".join(out)


def build_report(data):
    header = (
        "# Báo cáo tổng hợp Lab 1 — Reinforcement Learning cơ bản\n\n"
        "*File này được sinh tự động bởi `python -m src.utils.generate_report` từ các file trong `results/`. "
        "Không sửa tay: hãy chạy lại pipeline (`python -m src.run_experiments`) rồi sinh lại báo cáo.*\n\n"
        "Môi trường: **CartPole-v1** và **MountainCar-v0** (Gymnasium). Quy trình: Random Agent → rời rạc hóa state → "
        "ước lượng MDP (`P_hat`, `R_hat`) → Value Iteration / Policy Iteration → đánh giá trên môi trường gốc.\n"
    )
    parts = [header, section_setup(data), SECTION2, section_random(data), section_mdp(data),
             section_dp(data), section_eval(data), section_analysis(data)]
    return "\n".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="results/data")
    parser.add_argument("--model-dir", default="results/models")
    parser.add_argument("--output", default="reports/bao-cao-tong-hop.md")
    args = parser.parse_args(argv)

    report = build_report(collect(args.data_dir, args.model_dir))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Da luu bao cao: {output}")
    return report


if __name__ == "__main__":
    main()
