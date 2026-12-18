import numpy as np
import pytest
import torch

from moco.augment import all_combos, augment
from moco.models import Policy
from moco.pareto import hypervolume, nondominated, normalized_hv
from moco.problems import MOKP, MOTSP
from moco.rollout import rollout, scalarize, uniform_prefs


def test_hypervolume_2d_exact():
    pts = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
    # union of three boxes to ref (4, 4): 3*1 + 2*1 + 1*1 = 6
    assert hypervolume(pts, [4, 4]) == pytest.approx(6.0)


@pytest.mark.parametrize("m", [3, 4])
def test_hypervolume_matches_monte_carlo(m):
    rng = np.random.default_rng(0)
    pts = rng.random((12, m))
    ref = np.ones(m)
    samples = rng.random((400_000, m))
    dominated = (samples[:, None, :] >= pts[None]).all(-1).any(-1)
    assert hypervolume(pts, ref) == pytest.approx(dominated.mean(), abs=4e-3)


def test_nondominated_drops_dominated_and_duplicates():
    pts = np.array([[1, 2], [2, 1], [2, 2], [1, 2]])
    assert nondominated(pts).tolist() == [True, True, False, False]


def test_normalized_hv_maximisation_box():
    # one KP solution at the ideal point fills the whole box
    assert normalized_hv(np.array([[30.0, 30.0]]), [5, 5], [30, 30], maximize=True) == pytest.approx(1.0)


@pytest.mark.parametrize("m", [2, 3])
def test_augmentation_preserves_tour_lengths(m):
    prob = MOTSP(n_obj=m)
    inst = prob.generate(3, 15)
    tours = torch.stack([torch.randperm(15) for _ in range(6)]).view(3, 2, 15)
    base = prob.evaluate(inst, tours)
    combos = all_combos(m)
    assert len(combos) == 8 ** m
    aug = augment(inst, combos[torch.randperm(len(combos))[:20]])
    for a in aug:
        assert torch.allclose(prob.evaluate(a, tours), base, atol=1e-5)


def test_uniform_prefs_match_literature_counts():
    assert uniform_prefs(2, 101).shape == (101, 2)
    assert uniform_prefs(3, 13).shape == (105, 3)
    assert torch.allclose(uniform_prefs(3, 13).sum(1), torch.ones(105))


def test_tsp_rollout_returns_permutations():
    prob = MOTSP(n_obj=2)
    model = Policy(prob.node_dim, 2, "tsp", layers=1)
    inst = prob.generate(5, 12)
    objs, logp, tours = rollout(model, prob, inst, torch.full((5, 2), 0.5), greedy=False)
    assert prob.is_feasible(inst, tours).all()
    assert torch.allclose(objs, prob.evaluate(inst, tours))
    assert tours[:, :, 0].eq(torch.arange(12)).all()  # POMO: one start per city
    assert logp.isfinite().all()


def test_kp_rollout_is_feasible_and_maximal():
    prob = MOKP(n_obj=2)
    model = Policy(prob.node_dim, 2, "kp", layers=1)
    inst = prob.generate(4, 50)
    objs, logp, sel = rollout(model, prob, inst, torch.full((4, 2), 0.5), greedy=False)
    assert prob.is_feasible(inst, sel).all()
    used = torch.einsum("bpn,bn->bp", sel.float(), inst[..., -1])
    leftover = 12.5 - used
    unpicked_fits = (~sel & (inst[..., -1].unsqueeze(1) <= leftover.unsqueeze(-1))).any(-1)
    assert not unpicked_fits.any()  # decoding stops only when nothing else fits
    assert torch.allclose(objs, prob.evaluate(inst, sel))


def test_scalarize_directions():
    objs = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    w = torch.tensor([0.8, 0.2])
    assert scalarize(objs, w, maximize=False).argmax() == 0
    assert scalarize(objs, w, maximize=True).argmax() == 1


def test_batched_sweep_matches_per_preference_loop():
    from moco.rollout import solve_sweep
    torch.manual_seed(0)
    prob = MOTSP(n_obj=2)
    model = Policy(prob.node_dim, 2, "tsp", layers=1).eval()
    inst = prob.generate(3, 10)
    prefs = uniform_prefs(2, 5)
    combos = all_combos(2)[:4]
    out = solve_sweep(model, prob, inst, prefs, combos, max_batch=7)
    aug = augment(inst, combos)
    for wi, w in enumerate(prefs):
        with torch.no_grad():
            objs = torch.cat([rollout(model, prob, a, w.expand(3, 2), greedy=True)[0] for a in aug], dim=1)
        best = scalarize(objs, w, maximize=False).argmax(1)
        assert torch.allclose(out[:, wi], objs[torch.arange(3), best], atol=1e-5)


def test_resume_reproduces_uninterrupted_training(tmp_path):
    from moco import train
    common = ["epochs=2", "episodes_per_epoch=8", "batch_size=4", "n=6", "layers=1", "device=cpu", "save_every=1"]
    train.main(["--set", *common, f"out_dir={tmp_path / 'full'}"])
    train.main(["--set", *common, f"out_dir={tmp_path / 'resumed'}",
                "--resume", str(tmp_path / "full" / "epoch-1.pt")])
    full = torch.load(tmp_path / "full" / "epoch-2.pt", weights_only=False)["model"]
    resumed = torch.load(tmp_path / "resumed" / "epoch-2.pt", weights_only=False)["model"]
    for k in full:
        assert torch.allclose(full[k], resumed[k], atol=1e-6), k


def test_encoder_output_depends_on_preference():
    torch.manual_seed(0)
    prob = MOTSP(n_obj=2)
    model = Policy(prob.node_dim, 2, "tsp", layers=3)
    # make the preference path non-trivial, as after training
    for layer in model.encoder:
        for norm in (layer.norm1, layer.norm2):
            torch.nn.init.normal_(norm.film.weight, std=0.1)
    inst = prob.generate(4, 20)
    h1 = model.encode(inst, torch.tensor([[1.0, 0.0]]).expand(4, 2))["h"]
    h2 = model.encode(inst, torch.tensor([[0.0, 1.0]]).expand(4, 2))["h"]
    assert ((h1 - h2).norm() / h1.norm()).item() > 0.05


def test_random_combos_distinct_with_identity():
    from moco.augment import random_combos
    c = random_combos(2, 16, seed=3)
    assert c.shape == (16, 2)
    assert (c[0] == 0).all()
    assert len({tuple(r.tolist()) for r in c}) == 16
    assert torch.equal(c, random_combos(2, 16, seed=3))


def test_aug_select_bounds():
    import numpy as np
    from moco.aug_select import SubsetScorer, run
    from moco.rollout import uniform_prefs
    rng = np.random.default_rng(0)
    objs = (rng.random((6, 11, 8, 2)) * 5 + 10).astype(np.float32)
    s = SubsetScorer(objs, uniform_prefs(2, 11).numpy(), np.array([35.0, 35.0]), np.array([0.0, 0.0]), False)
    r = run(s, [1, 2, 8], n_random=3, seed=0)
    rows = {x["k"]: x for x in r["rows"]}
    assert rows[1]["oracle"] == rows[1]["random"] == r["base_hv"]
    assert abs(rows[8]["oracle"] - r["full_hv"]) < 1e-12  # all 8 transforms = full augmentation
    assert rows[2]["oracle"] >= rows[2]["random"] - 1e-12
