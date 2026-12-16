import unittest

import numpy as np
import pandas as pd

from src import player_simulation as sim


class PlayerTests(unittest.TestCase):
    def test_player_identity(self):
        starters = pd.DataFrame([
            [1, "home", 10, "D'Ángelo"], [1, "away", 20, "D'Ángelo"],
            [2, "home", 10, "D'Ángelo"], [2, "home", 30, "D Angelo"],
            [3, "home", 10, "D'Ángelo"], [4, "away", 10, "D'Ángelo"],
        ], columns=["game_id", "side", "player_id", "name"])
        shots = pd.DataFrame([
            [1, "home", 53], [1, "home", 53], [1, "away", 55],
            [2, "home", 53], [3, "home", 53], [3, "home", 56],
            [4, "home", 53], [5, "home", 53],
        ], columns=["game_id", "side", "shooter_id"])
        shots["name"] = "D&#039;Angelo"
        linked = sim.link_players(starters, shots)
        self.assertEqual(linked.player_id.tolist(), [10, 10, 20])
        self.assertEqual(linked.game_id.tolist(), [1, 1, 1])
