"""象棋仿真注册（实现全部在 chess-sim 仓库）。

本文件是 rlinf_test 里唯一与象棋业务相关的代码：只做导入转发，
保证 fork 与上游的差异最小、每月 rebase 只冲突在这两行。

部署时需要把 chess-sim 的 src 加入 PYTHONPATH：

    export PYTHONPATH=/root/workspace/chess-sim/src
"""

try:
    from chess_sim.env.chess_env import ChessEnv, ChessRobosuiteEnv  # noqa: F401
except ImportError as exc:  # pragma: no cover - 部署环境缺失时才触发
    raise ImportError(
        "chess 仿真实现已迁到 chess-sim 仓库，请设置 PYTHONPATH=/root/workspace/chess-sim/src"
    ) from exc

__all__ = ["ChessEnv", "ChessRobosuiteEnv"]
