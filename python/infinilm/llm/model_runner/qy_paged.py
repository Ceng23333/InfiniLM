"""Translate scheduler-owned QY KV pages to decode and prefill work."""

from collections import Counter
from dataclasses import dataclass

PAGE = 256


@dataclass
class PageWork:
    tokens: list[int]
    starts: list[int]
    tables: list[list[int]]
    slots: list[int]


def plan_paged(output, num_blocks, capacity, max_batch_size):
    """Validate the whole step before either TP worker writes the pool.

    Decode requests lead the scheduler output. Each scheduled prompt chunk
    uses its own variable-length attention pass. Shared prefix blocks can be
    read by more than one sequence, but no shared block may be overwritten.
    """
    requests = output.scheduled_requests
    split = output.num_decode_requests
    if not 0 <= split <= len(requests) <= max_batch_size or not requests:
        raise ValueError("Invalid QY scheduler batch")
    decode = PageWork([], [], [], [])
    prompts = []
    owners = Counter()
    written = set()
    for i, req in enumerate(requests):
        if i < split:
            start = req.get_total_length() - 1
            tokens = [(req.generated_token_ids or req.prompt_token_ids)[-1]]
        else:
            start = req.num_local_cached_tokens
            ids = req.get_input_tokens()
            count = req.num_scheduled_tokens
            stop = len(ids) if count is None else start + count
            if stop > len(ids):
                raise ValueError("Scheduled QY prompt exceeds input")
            tokens = list(ids[start:stop])
        stop = start + len(tokens)
        if start < 0 or not tokens or stop > capacity:
            raise ValueError("Invalid QY sequence range")
        required = (stop + PAGE - 1) // PAGE
        table = list(req.block_table[:required])
        slots = list(req.slot_mapping)
        if (
            len(table) != required
            or len(set(table)) != required
            or any(not 0 <= block < num_blocks for block in table)
        ):
            raise ValueError("Invalid QY block table")
        if len(slots) != len(tokens) or any(
            slot != table[pos // PAGE] * PAGE + pos % PAGE
            for pos, slot in enumerate(slots, start)
        ):
            raise ValueError("QY slot mapping does not match allocated pages")
        owners.update(table)
        written.update(table[start // PAGE :])
        if i < split:
            decode.tokens.extend(tokens)
            decode.starts.append(start)
            decode.tables.append(table)
            decode.slots.extend(slots)
        else:
            prompts.append(PageWork(tokens, [start], [table], slots))
    if any(owners[page] != 1 for page in written):
        raise ValueError("Concurrent QY write to a shared KV page")
    return decode, prompts
