import gymnasium

# pytest 與 entry point 兩條平行 import 路徑可能重複執行本檔，防重註冊避免警告
if "SwimmingSquidBattle-v0" not in gymnasium.registry:
    gymnasium.register(
        id="SwimmingSquidBattle-v0",
        entry_point="games.swimming_squid_battle.rl.env:SwimmingSquidBattleEnv",
    )
