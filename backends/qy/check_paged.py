"""CPU tests for physical KV mapping, real paged scheduling and mixed batches."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

from infinilm.llm.model_runner.model_runner import ModelRunner
from infinilm.llm.model_runner.qy_minicpm import QyMiniCPM
from infinilm.llm.model_runner.qy_paged import plan_paged
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams
from infinilm.llm.scheduler import Scheduler, SchedulerOutput


class PagedChecks(unittest.TestCase):
    @staticmethod
    def request(i, n):
        return InferenceRequest(
            str(i),
            prompt_token_ids=[i + 1] * n,
            sampling_params=SamplingParams(temperature=0, max_tokens=32),
        )

    def test_noncontiguous_mixed(self):
        a, b = self.request(0, 256), self.request(1, 270)
        a.append_generated_token_id(42)
        a.block_table = [6, 1]
        a.slot_mapping = [256]
        b.num_local_cached_tokens = 256
        b.num_scheduled_tokens = 14
        b.block_table = [5, 2]
        b.slot_mapping = list(range(512, 526))
        out = SchedulerOutput([a, b], True, num_decode_requests=1)
        dec, pre = plan_paged(out, 8, 1024, 4)
        self.assertEqual((dec.tokens, dec.starts, dec.slots), ([42], [256], [256]))
        self.assertEqual(pre[0].tables, [[5, 2]])
        self.assertEqual(pre[0].tokens, [2] * 14)
        qy = object.__new__(QyMiniCPM)
        qy.paged = True
        qy.capacity = 1024
        qy.num_blocks = 8
        qy.row_count = 4
        qy.mixed_steps = qy.noncontiguous_steps = qy.prompt_chunks = 0
        qy._dispatch = Mock(side_effect=[[3], [4]])
        runner = SimpleNamespace(_qy_minicpm=True, model_engine=qy)
        self.assertEqual(ModelRunner._model_forward(runner, out), [3, 4])
        self.assertEqual(qy.mixed_steps, 1)
        for table, slot in [
            ([5, 2], 513),
            ([5, 1], 256),
            ([5, 8], 2048),
            ([5, 5], 1280),
            ([5], 256),
        ]:
            b.block_table = table
            b.slot_mapping = list(range(slot, slot + 14))
            with self.assertRaises(ValueError):
                plan_paged(out, 8, 1024, 4)

    def test_block_manager(self):
        sched = Scheduler(
            max_batch_size=4,
            num_blocks=16,
            block_size=256,
            max_num_batched_tokens=1024,
            enable_mixed_batching=True,
            chunked_prefill_size=256,
            enable_prefix_caching=False,
        )
        requests = [self.request(i, n) for i, n in enumerate([255, 513, 22, 301, 138])]
        for req in requests:
            sched.add_request(req)
        counts = Counter()
        for step in range(30):
            output = sched.schedule()
            if output is None:
                break
            batch = output.scheduled_requests
            dec, pre = plan_paged(output, 16, 4096, 4)
            counts["mixed"] += int(bool(dec.tokens and pre))
            counts["resumed"] += sum(p.starts[0] > 0 for p in pre)
            counts["boundary"] += sum(i == 256 for i in dec.starts)
            sched.accept_model_output(batch, [None] * len(batch), None)
            for req in batch:
                if req.chunked_prefill_pending:
                    req.num_computed_tokens = (
                        req.num_local_cached_tokens + req.num_scheduled_tokens
                    )
                    sched.commit_computed_tokens(req, req.num_computed_tokens)
                else:
                    sched.commit_computed_tokens(req, req.get_total_length())
                    req.append_generated_token_id(21)
                    if req.get_num_generated_tokens() == 6:
                        req.mark_canceled()
            sched.complete_requests(batch)
        self.assertTrue(all(req.is_finished() for req in requests))
        self.assertGreater(counts["mixed"], 0)
        self.assertGreater(counts["boundary"], 0)
        self.assertGreater(counts["resumed"], 0)
        self.assertEqual(sched.cache_manager.get_total_usable_blocks(), 16)
        self.assertTrue(sched.cache_manager.try_free_blocks(16))
        self.assertEqual(sched.cache_manager.get_num_free_blocks(), 16)


if __name__ == "__main__":
    unittest.main()
