import pytest

torch = pytest.importorskip("torch")

from infinilm.constraints import ConstraintError, mask_logits


def test_mask_logits_keeps_only_allowed_ids():
    logits = torch.tensor([1.0, 5.0, 3.0, 4.0])
    masked = mask_logits(logits, [0, 2, 2])

    assert masked.tolist() == [1.0, float("-inf"), 3.0, float("-inf")]
    assert logits.tolist() == [1.0, 5.0, 3.0, 4.0]


def test_mask_logits_rejects_empty_allow_list():
    with pytest.raises(ConstraintError):
        mask_logits(torch.zeros(4), [])


def test_mask_logits_supports_prefill_row_vectors():
    logits = torch.tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    masked = mask_logits(logits, [0, 2])

    assert masked.tolist() == [[1.0, float("-inf"), 3.0], [4.0, float("-inf"), 6.0]]


def test_mask_logits_supports_mixed_per_row_allow_lists():
    logits = torch.tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    masked = mask_logits(logits, [{0}, None])

    assert masked.tolist() == [[1.0, float("-inf"), float("-inf")], [4.0, 2.0, 6.0]]
