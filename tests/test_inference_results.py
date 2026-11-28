import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from classify_qwen import json_object, normalized_clock, normalized_identity, normalized_score
from export_broadcast import collect_events, collect_scoreboard


class VideoEvidenceTest(unittest.TestCase):
    def test_role_and_number_are_constrained(self):
        self.assertEqual(normalized_identity(json_object('Answer: {"role":"referee","number":null}')),
                         ("referee", None))
        self.assertEqual(normalized_identity(json_object('{"role":"goalkeeper","number":"31"}')),
                         ("goalkeeper", "31"))
        self.assertEqual(normalized_identity({"role": "spectator", "number": "7 or 10"}), ("unknown", None))
        self.assertIsNone(normalized_clock("12:65"))
        self.assertIsNone(normalized_score([False, 1]))

    def test_event_agreement_uses_video_time_and_clip_only_is_labelled(self):
        windows = [{"start": 0, "end": 7000, "predictions": [["start of half game", .6]]},
                   {"start": 5000, "end": 13_000, "predictions": [["throw in", .4]]}]
        events = collect_events(windows, [{"start": 0, "end": 7000, "event": "kickoff", "at": 6000}])
        kickoff = next(event for event in events if event["kind"] == "kickoff")
        self.assertEqual(kickoff["at"], 6000)
        self.assertEqual(kickoff["evidence"], ["Qwen3-VL", "SoccerMaster"])
        self.assertEqual(next(event for event in events if event["kind"] == "throw in")["detail"],
                         "区間の候補 · SoccerMaster")

    def test_motion_locks_the_kickoff_to_observed_play(self):
        frames = []
        for index, shift in enumerate([0, 0, 0, 0, 250, 500]):
            people = [[pid, pid * 40 + shift, 50, 1] for pid in range(12)]
            frames.append([index * 1000, None, None, people, None, None, 0])
        window = {"start": 0, "end": 5000,
                  "predictions": [["substitution", .4], ["start of half game", .35]]}
        events = collect_events([window], [], frames)
        self.assertEqual([(event["kind"], event["at"]) for event in events], [("kickoff", 4000)])

    def test_single_scoreboard_reading_is_not_treated_as_observed(self):
        first = {"at": 0, "clock": "04:45", "score": [0, 0]}
        second = {"at": 6000, "clock": "04:51", "score": [0, 0]}
        self.assertEqual(collect_scoreboard([first]), [])
        self.assertEqual(collect_scoreboard([first, second]), [second])
        self.assertEqual(collect_scoreboard([first, {**second, "clock": "62:22", "score": [4, 0]}]), [])


if __name__ == "__main__":
    unittest.main()
