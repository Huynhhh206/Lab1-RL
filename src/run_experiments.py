"""Chay TOAN BO pipeline Lab 1 bang mot lenh, voi tham so tuong minh de tai lap.

Thu tu: Random Agent -> uoc luong MDP -> Value Iteration -> Policy Iteration
        -> danh gia tren env goc (Random/VI/PI) -> bang so sanh -> bao cao.

Vi du:
    python -m src.run_experiments
    python -m src.run_experiments --cartpole-episodes 500 --seed 42 --eval-episodes 100 --eval-seed 123
    python -m src.run_experiments --skip-collect      # dung lai transitions san co
    python -m src.run_experiments --skip-eval         # khong can gymnasium (chi DP + thong ke)

Luu y: Random Agent va danh gia can thu vien gymnasium; cac buoc con lai chi can numpy.
"""
import argparse

from src.mdp import compare_results, model_estimation, policy_iteration, value_iteration

ENV_KEYS = ["cartpole", "mountaincar"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", choices=ENV_KEYS + ["all"], default="all")
    parser.add_argument("--seed", type=int, default=42, help="Seed thu thap du lieu Random Agent")
    parser.add_argument("--cartpole-episodes", type=int, default=500,
                        help="So episode Random Agent tren CartPole (>=100)")
    parser.add_argument("--mountaincar-episodes", type=int, default=100,
                        help="So episode Random Agent tren MountainCar (>=100)")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-6)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=123)
    parser.add_argument("--skip-collect", action="store_true",
                        help="Bo qua Random Agent, dung transitions co san")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Bo qua danh gia tren env goc (khong can gymnasium)")
    parser.add_argument("--skip-report", action="store_true")
    return parser.parse_args(argv)


def run_env(env_key, args):
    episodes = args.cartpole_episodes if env_key == "cartpole" else args.mountaincar_episodes
    print(f"\n{'=' * 60}\n{env_key.upper()}\n{'=' * 60}")

    if not args.skip_collect:
        from src.agents.random_agent import run_random_agent

        print(f"\n[1/5] Random Agent: {episodes} episodes, seed={args.seed}")
        run_random_agent(env_key, episodes=episodes, seed=args.seed)

    print("\n[2/5] Uoc luong MDP")
    model_estimation.estimate_mdp(env_key, gamma=args.gamma)

    model_path = f"results/models/{env_key}_mdp.json"
    print(f"\n[3/5] Value Iteration (gamma={args.gamma}, theta={args.theta})")
    value_iteration.run_and_save(model_path, args.gamma, args.theta)
    print(f"\n[4/5] Policy Iteration (gamma={args.gamma}, theta={args.theta})")
    policy_iteration.run_and_save(model_path, args.gamma, args.theta)

    if not args.skip_eval:
        from src.mdp.evaluate_policy import evaluate, evaluate_random

        print(f"\n[5/5] Danh gia tren env goc: {args.eval_episodes} episodes, seed={args.eval_seed}")
        evaluate_random(env_key, args.eval_episodes, args.eval_seed)
        for algo in ["value_iteration", "policy_iteration"]:
            evaluate(env_key, f"results/models/{env_key}_{algo}_policy.npz",
                     args.eval_episodes, args.eval_seed)


def main(argv=None):
    args = parse_args(argv)
    selected = ENV_KEYS if args.env == "all" else [args.env]
    for env_key in selected:
        run_env(env_key, args)

    print(f"\n{'=' * 60}\nTONG HOP\n{'=' * 60}")
    compare_results.main_with_args([])
    if not args.skip_report:
        from src.utils import generate_report

        generate_report.main([])


if __name__ == "__main__":
    main()
