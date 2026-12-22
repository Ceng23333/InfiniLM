"""CPU checks for the QY runner's scheduler boundary. No model weights needed."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

from infinilm.llm.model_runner.model_runner import ModelRunner
from infinilm.llm.model_runner.qy_minicpm import QyMiniCPM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams
from infinilm.llm.static_scheduler import StaticScheduler


class BatchContracts(unittest.TestCase):
    def setUp(self):
        self.qy = object.__new__(QyMiniCPM)
        self.qy.row_count = 4
        self.qy.paged = False
        self.qy.prompt_chunks = 0
        self.qy.mixed_steps = 0
        self.qy.capacity = 512
        self.qy.decode_steps = Counter()
        self.qy.prefills = 0
        self.qy.links = [Mock(), Mock()]

    def test_invalid_dispatch(self):
        for tokens, starts, rows, pre in [
            ([3, 4], [0, 2], [1, 1], False),
            ([3, 4], [0, 2], [1, 2], True),
            ([3, 4], [511], [1], True),
            ([3], [512], [1], False),
            ([3], [-1], [1], False),
            ([3], [0], [4], False),
            ([3], [0], [-1], False),
            ([3], [0, 0], [0, 1], False),
            ([], [0], [0], True),
        ]:
            with self.assertRaises(ValueError):
                self.qy.predict_batch(tokens, starts, rows, prefill=pre)
        for link in self.qy.links:
            link.send.assert_not_called()

    def test_rank_disagreement_and_wrong_lengths(self):
        for a, b in [([5, 6], [6, 5]), ([5], [5]), ([1, 2, 3], [1, 2, 3])]:
            self.qy.recv = Mock(side_effect=[a, b])
            with self.assertRaises(RuntimeError):
                self.qy.predict_batch([4, 8], [15, 511], [3, 0], prefill=False)

    def test_rotating_and_refilled_leases(self):
        sched = StaticScheduler(
            max_cache_len=512, cache_capacity=4, enable_prefix_caching=False
        )
        reqs = [
            InferenceRequest(
                str(i),
                prompt_token_ids=[i + 1] * (i + 2),
                sampling_params=SamplingParams(temperature=0),
            )
            for i in range(5)
        ]
        for req in reqs:
            sched.add_request(req)
        engine = SimpleNamespace(_qy_minicpm=True, model_engine=self.qy)
        seen = []
        for step in range(10):
            out = sched.schedule()
            rs = out.scheduled_requests
            expected = [r.get_total_length() + int(r.request_id) * 30 for r in rs]
            self.qy.recv = Mock(side_effect=[expected, expected])
            self.assertEqual(ModelRunner._model_forward(engine, out), expected)
            toks, starts, tables, slots = self.qy.links[0].send.call_args.args[0]
            rows = [table[0] // 2 for table in tables]
            self.assertEqual(rows, out.physical_rows)
            if out.is_prefill:
                self.assertEqual(toks, list(rs[0].prompt_token_ids))
                self.assertEqual(starts, [0])
            else:
                self.assertEqual(toks, [r.generated_token_ids[-1] for r in rs])
                self.assertEqual(starts, [r.get_total_length() - 1 for r in rs])
            seen.append((list(rows), [r.request_id for r in rs]))
            sched.accept_model_output(
                rs, [r._static_cache_lease_generation for r in rs], rows
            )
            for req, token in zip(rs, expected):
                req.append_generated_token_id(token)
            sched.complete_requests(rs)
            if step == 5:
                reqs[2].abort()
        self.assertEqual(seen[4], ([0, 1, 2, 3], ["0", "1", "2", "3"]))
        self.assertEqual(seen[5], ([1, 2, 3, 0], ["1", "2", "3", "0"]))
        self.assertIn(([2], ["4"]), seen[6:])
        self.assertIn(([3, 0, 1, 2], ["3", "0", "1", "4"]), seen[6:])


if __name__ == "__main__":
    unittest.main()
