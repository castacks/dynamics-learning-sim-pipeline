import unittest

import numpy as np

from sim.simulator.simulator import Simulator
from sim.terrain.world import BaseWorld


class PlaneWorld(BaseWorld):
    def get_height(self, x: float, y: float) -> float:
        return x + 2.0 * y

    def get_pitch_roll(self, x: float, y: float, eps: float = 1e-3):
        return -np.arctan(1.0), np.arctan(2.0)


class HeadingRelativePitchTest(unittest.TestCase):
    def setUp(self):
        self.world = PlaneWorld()

    def test_pitch_follows_vehicle_heading(self):
        pitch_x = self.world.get_pitch_along_heading(0.0, 0.0, 0.0)
        pitch_y = self.world.get_pitch_along_heading(0.0, 0.0, np.pi / 2)
        pitch_reverse_x = self.world.get_pitch_along_heading(0.0, 0.0, np.pi)

        self.assertAlmostEqual(pitch_x, -np.arctan(1.0), places=6)
        self.assertAlmostEqual(pitch_y, -np.arctan(2.0), places=6)
        self.assertAlmostEqual(pitch_reverse_x, np.arctan(1.0), places=6)

    def test_simulator_stores_heading_relative_pitch_and_global_roll(self):
        simulator = Simulator(backend=None, world=self.world)
        initial_state = np.zeros(7)
        initial_state[2] = np.pi / 2

        state = simulator.reset(initial_state)

        self.assertAlmostEqual(state[5], -np.arctan(2.0), places=6)
        self.assertAlmostEqual(state[4], np.arctan(2.0), places=6)


if __name__ == "__main__":
    unittest.main()
