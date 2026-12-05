import os
import sys
import unittest

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from my_agent import MyAgent  # noqa: E402


def make_state(bird_y, top, bottom, screen_height=800):
    return {
        'bird_y': bird_y,
        'bird_velocity': 0,
        'bird_x': 100,
        'pipes': [{'x': 300, 'top': top, 'bottom': bottom, 'width': 80}],
        'screen_width': 600,
        'screen_height': screen_height,
    }


class BuildStateTest(unittest.TestCase):
    def setUp(self):
        self.agent = MyAgent(show_screen=False)

    def test_distance_to_gap_is_zero_when_bird_is_at_gap_centre(self):
        # gap centre = (300 + 500) / 2 = 400 px, bird at 400 px
        phi = self.agent.build_state(make_state(bird_y=400, top=300, bottom=500))
        self.assertAlmostEqual(phi[4], 0.0)

    def test_distance_to_gap_is_normalised_pixel_distance(self):
        # gap centre 400 px, bird at 200 px -> |200 - 400| / 800 = 0.25
        phi = self.agent.build_state(make_state(bird_y=200, top=300, bottom=500))
        self.assertAlmostEqual(phi[3], 0.5)
        self.assertAlmostEqual(phi[4], 0.25)

    def test_distance_to_gap_matches_reward_shaping_distance(self):
        state = make_state(bird_y=650, top=100, bottom=300)
        phi = self.agent.build_state(state)
        expected = abs(650 - 200) / 800
        self.assertAlmostEqual(phi[4], expected)


if __name__ == '__main__':
    unittest.main()
