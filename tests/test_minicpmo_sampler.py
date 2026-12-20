"""The MiniCPM-o adapter's step-1 sampler, on CPU (no model)."""
import pytest

torch = pytest.importorskip('torch')
from opp_minicpmo import adapter as m  # noqa: E402

RULES = dict(temperature=0.7, top_p=0.8, top_k=100, repetition_penalty=1.1)


def test_penalised_ids_window_and_order():
    assert m.get_penalized_token_ids(list(range(200)), [5, 300]) == list(range(72, 200)) + [5, 300]
    assert m.get_penalized_token_ids([1, 2, 1], [2, 3]) == [1, 2, 3]


def test_forbidden_and_penalty():
    lg = torch.tensor([2.0, -2.0, 1.0, 0.5])
    out = m.get_processed_logits(lg, [0, 1], do_sample=False, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=2.0,
                            forbidden_ids=[3])
    assert out.tolist() == [[1.0, -4.0, 1.0, float('-inf')]]


def test_length_penalty_on_end_tokens_only():
    lg = torch.tensor([2.0, -2.0, 1.0])
    out = m.get_processed_logits(lg, [], do_sample=False, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                            length_penalty=0.5, terminator_ids=[0, 1])
    assert out.tolist() == [[4.0, -1.0, 1.0]]


def test_top_k_and_top_p():
    lg = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    out = m.get_processed_logits(lg, [], do_sample=True, temperature=1.0, top_p=0.7, top_k=3, repetition_penalty=1.0)
    assert torch.isfinite(out[0]).tolist() == [True, True, False, False]


def test_seeded_draws_repeat():
    lg = torch.randn(1000, generator=torch.Generator().manual_seed(1))
    draw = lambda: [m.sample_text_token(lg, [], do_sample=True, generator=g, **RULES) for g in [torch.Generator().manual_seed(9)] * 5]
    assert draw() == draw()


def test_input_logits_are_not_changed():
    lg = torch.tensor([2.0, 1.0, 0.0])
    m.get_processed_logits(lg, [0], do_sample=True, forbidden_ids=[2], **RULES)
    assert lg.tolist() == [2.0, 1.0, 0.0]
