import subprocess, sys
import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

def _env(**kw):
    return gym.make("SwimmingSquidBattle-v0", **kw).unwrapped

def test_registration_and_spaces():
    env = _env(opponent="none")
    assert env.action_space.n == 5
    assert env.observation_space.shape == (55,)
    env.reset(seed=0); env.close()

def test_check_env():
    check_env(_env(opponent="none"), skip_render_check=True)

def test_reset_seed_reproducible():
    env = _env(opponent="none")
    o1, _ = env.reset(seed=7)
    o2, _ = env.reset(seed=7)
    assert np.array_equal(o1, o2)
    env.close()

def test_up_action_moves_up():
    env = _env(opponent="none")
    env.reset(seed=1)
    obs, _, term, _, _ = env.step(0)   # UP
    assert not term and obs[1] < 0.5
    env.close()

def test_reward_equals_score_delta():
    env = _env(opponent="none")
    env.reset(seed=3)
    prev = env.game.squid1.score
    _, r, term, _, info = env.step(1)
    if not term:                       # 終局步另有 ±1 勝負項，跳過此測試
        assert np.isclose(r, info["score"] - prev)
    env.close()

def test_episode_terminates_with_result():
    env = _env(opponent="random")
    env.reset(seed=5)
    for _ in range(2000):
        _, _, term, _, info = env.step(env.action_space.sample())
        if term:
            assert info["result"] in {"win", "lose", "draw"}
            assert "score" in info and "opp_score" in info
            break
    else:
        raise AssertionError("episode did not terminate")
    env.close()

def test_reset_after_terminated():
    env = _env(opponent="random")
    env.reset(seed=5)
    while not env.step(env.action_space.sample())[2]:
        pass
    obs, info = env.reset(seed=6)
    assert obs.shape == (55,)
    _, _, term, _, _ = env.step(0)
    assert not term
    env.close()

def test_invalid_opponent_raises():
    import pytest
    with pytest.raises(ValueError):
        _env(opponent="mcts")

def test_invalid_action_raises():
    env = _env(opponent="none")
    env.reset(seed=0)
    import pytest
    with pytest.raises(ValueError):
        env.step(5)
    env.close()

def test_import_without_display():
    code = "import games.swimming_squid_battle.rl.env"
    r = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
