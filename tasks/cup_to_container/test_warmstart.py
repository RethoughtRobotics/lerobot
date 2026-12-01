"""Tests of warmstart.py: python -m pytest tasks/cup_to_container/test_warmstart.py"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from warmstart import SOURCE_KEY, DecayBranch, pcgrad, pcgrad_backward, subset, wsd_lambda  # noqa: E402


def test_pcgrad_no_conflict_is_the_sum():
    g1, g2 = torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])
    out, cos = pcgrad(g1, g2)
    assert torch.allclose(out, g1 + g2) and cos > 0


def test_pcgrad_conflict_removes_the_opposing_parts():
    g1, g2 = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
    out, cos = pcgrad(g1, g2)
    assert cos < 0
    # each projected gradient is orthogonal to the other's original
    p1 = g1 - g1.dot(g2) / g2.dot(g2) * g2
    p2 = g2 - g1.dot(g2) / g1.dot(g1) * g1
    assert abs(p1.dot(g2)) < 1e-6 and abs(p2.dot(g1)) < 1e-6
    assert torch.allclose(out, p1 + p2)


def test_wsd_warms_up_then_holds():
    f = wsd_lambda(4)
    assert [f(s) for s in range(6)] == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    assert wsd_lambda(0)(0) == 1.0


def test_subset_indexes_tensors_and_lists():
    batch = {"x": torch.arange(4), "task": list("abcd"), "scalar": torch.tensor(3)}
    out = subset(batch, torch.tensor([True, False, True, False]))
    assert out["x"].tolist() == [0, 2] and out["task"] == ["a", "c"] and out["scalar"].item() == 3


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([1.0, -1.0]))

    def forward(self, batch):
        return ((batch["x"] @ self.w - batch["y"]) ** 2).mean(), {}


def test_pcgrad_backward_matches_the_plain_step_without_conflict():
    torch.manual_seed(0)
    model = Linear()
    x, y = torch.randn(6, 2), torch.randn(6)
    src = torch.tensor([0, 0, 0, 0, 1, 1])
    # targets from one line: both sources pull the same way
    y = x @ torch.tensor([2.0, 0.5])
    loss, _ = model({"x": x, "y": y})
    plain = torch.autograd.grad(loss, [model.w])[0]
    _, stats = pcgrad_backward(model, {"x": x, "y": y, SOURCE_KEY: src}, [model.w], autocast=False)
    assert stats["grad_cos"] > 0
    assert torch.allclose(model.w.grad, plain, atol=1e-6)


def test_decay_branch_restores_the_stable_state():
    model = Linear()
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    batch = {"x": torch.randn(4, 2), "y": torch.randn(4)}

    def step():
        opt.zero_grad()
        model(batch)[0].backward()
        opt.step()

    step()
    before = model.w.detach().clone()
    seen = {}

    def save():
        seen["w"] = model.w.detach().clone()
        seen["lr"] = opt.param_groups[0]["lr"]

    DecayBranch(model, opt, steps=5).run(step, save)
    assert not torch.allclose(seen["w"], before)  # the branch trained
    assert seen["lr"] == 0.0  # and ended at zero
    assert torch.equal(model.w, before) and opt.param_groups[0]["lr"] == 0.1  # the stable run is untouched


def test_decay_branch_shapes_follow_the_paper():
    """1-sqrt sits above linear through the branch and both reach zero (Hagele et al. 2024, Section 3.2)."""
    model = torch.nn.Linear(1, 1)
    lrs = {}
    for shape in ("linear", "1-sqrt"):
        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        seen = []
        DecayBranch(model, opt, steps=4, shape=shape).run(lambda: seen.append(opt.param_groups[0]["lr"]), lambda: None)
        lrs[shape] = seen
    assert lrs["linear"] == [0.75, 0.5, 0.25, 0.0]
    assert lrs["1-sqrt"] == [1 - 0.25**0.5, 1 - 0.5**0.5, 1 - 0.75**0.5, 0.0]


def test_blend_ends_and_middle():
    from interpolate import blend

    base = {"w": torch.zeros(3), "n": torch.tensor([1])}
    tuned = {"w": torch.ones(3), "n": torch.tensor([7])}
    assert torch.equal(blend(base, tuned, 0.0)["w"], base["w"])
    assert torch.equal(blend(base, tuned, 1.0)["w"], tuned["w"])
    assert torch.allclose(blend(base, tuned, 0.25)["w"], torch.full((3,), 0.25))
    assert blend(base, tuned, 0.5)["n"].item() == 7  # integer tensors are not blended
