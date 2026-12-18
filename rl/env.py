import math
import os

# 測試／訓練環境無顯示器，需在 import pygame（經 ..src.game）之前先設 dummy 驅動
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..src.game import SwimmingSquidBattle
from ..src.game_state import RunningState

ACTIONS: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "NONE")
MAX_FOODS: int = 10
OBS_DIM: int = 55

# LEVEL_PROPERTIES 最大速度與最大等級，用於觀測歸一化
_VEL_MAX = 30
_LV_MAX = 6


class SwimmingSquidBattleEnv(gym.Env):
    """將 SwimmingSquidBattle 包成無視窗單智能體 Gymnasium env，智能體控制 1P。"""

    metadata = {"render_modes": []}

    def __init__(
        self,
        level: int = 1,
        level_file: str = "",
        opponent: str = "random",
        game_times: int = 1,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if opponent not in ("random", "none"):
            raise ValueError(f"opponent 只能是 'random' 或 'none'，收到: {opponent!r}")
        self.level = level
        self.level_file = level_file
        self.opponent = opponent
        self.game_times = game_times
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.game: SwimmingSquidBattle | None = None
        self._rng: np.random.Generator | None = None
        self._last_seed: int | None = None
        self._last_score = 0

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # 遊戲內部用 stdlib random 決定食物位置與移動，需與 np_random 同步播種
        self._rng = np.random.default_rng(self.np_random)
        # 未給新種子時延用上次種子，讓無參 reset() 可重現（env_checker 要求）
        if seed is not None:
            self._last_seed = seed
        if self.game is None:
            self.game = SwimmingSquidBattle(
                level=self.level, level_file=self.level_file, game_times=self.game_times
            )
        # 建構函數也會消費亂數，統一在建好遊戲後重新播種，讓首次與重用後的首次對齊
        random.seed(self._last_seed)
        self.game.reset()
        # 跳過開場動畫，直接進入遊玩狀態
        self.game.set_game_state(RunningState.PLAYING)
        self._last_score = self.game.squid1.score
        return self._get_obs(), {}

    def step(self, action):
        if isinstance(action, (int, np.integer)) and 0 <= int(action) < len(ACTIONS):
            act = int(action)
        else:
            raise ValueError(f"action 只能是 0..{len(ACTIONS) - 1} 的整數，收到: {action!r}")
        if self.opponent == "random":
            opp = ACTIONS[int(self._rng.integers(0, 4))]
        else:
            opp = "NONE"
        self.game.update({"1P": [ACTIONS[act]], "2P": [opp]})

        score = self.game.squid1.score
        reward = float(score - self._last_score)
        self._last_score = score

        terminated = not self.game.is_running
        result = None
        if terminated:
            # 終局額外加上勝負項，不自己發明其他獎勵
            if score > self.game.squid2.score:
                result, reward = "win", reward + 1
            elif score < self.game.squid2.score:
                result, reward = "lose", reward - 1
            else:
                result = "draw"

        info = {
            "score": int(score),
            "opp_score": int(self.game.squid2.score),
            "result": result,
        }
        return self._get_obs(), reward, terminated, False, info

    def _get_obs(self) -> np.ndarray:
        both = self.game.get_data_from_game_to_player()
        data = both["1P"]
        pg = self.game.playground
        obs = np.zeros(OBS_DIM, dtype=np.float32)

        def put_squid(base: int, x: float, y: float, w: float, h: float,
                      vel: float, lv: float, score: float) -> None:
            obs[base + 0] = (x - pg.left) / pg.width
            obs[base + 1] = (y - pg.top) / pg.height
            obs[base + 2] = w / pg.width
            obs[base + 3] = h / pg.height
            obs[base + 4] = vel / _VEL_MAX
            obs[base + 5] = lv / _LV_MAX
            obs[base + 6] = score / max(data["score_to_pass"], 1)

        put_squid(0, data["self_x"], data["self_y"], data["self_w"], data["self_h"],
                  data["self_vel"], data["self_lv"], data["score"])
        # 對方分數取自公開字典的 2P 視角（["2P"]["score"] 即 squid2.score）
        put_squid(7, data["opponent_x"], data["opponent_y"], data["opponent_w"],
                  data["opponent_h"], data["opponent_vel"], data["opponent_lv"],
                  both["2P"]["score"])

        limit = self.game._frame_limit
        obs[14] = max(limit - data["frame"], 0) / max(limit, 1)

        self_x, self_y = data["self_x"], data["self_y"]
        foods = sorted(
            data["foods"],
            key=lambda f: math.hypot(f["x"] - self_x, f["y"] - self_y),
        )[:MAX_FOODS]
        for i, f in enumerate(foods):
            obs[15 + 3 * i + 0] = (f["x"] - self_x) / pg.width
            obs[15 + 3 * i + 1] = (f["y"] - self_y) / pg.height
            obs[15 + 3 * i + 2] = f["score"] / 3.0
            obs[45 + i] = 1.0
        return obs
