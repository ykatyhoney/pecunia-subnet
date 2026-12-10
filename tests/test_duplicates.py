"""The copy check: altered and merged copies of a package are found, packages trained apart are not, and the
earliest commitment keeps its package in whatever order the packages are read."""
import hashlib
import itertools

import pytest

np = pytest.importorskip("numpy")

from pecunia import duplicates  # noqa: E402
from tests.helpers import CONTRACT, lora_package, random_lora  # noqa: E402

SECRET = "5f0c2a9e7d3b4c18a6e2f0b9d4c7a1e3"
WIDER = [f"model.language_model.layers.{i}.{name}" for i in range(4)
         for name in ("self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj")]


def name_of(label: str) -> str:
    """A package hash for a label."""
    return hashlib.sha256(label.encode()).hexdigest()


def size(b, a) -> float:
    """|B A|, without forming B A."""
    return float(np.sum((b.T @ b) * (a @ a.T))) ** 0.5


def altered(modules: dict, how: str, t: float = 0.0, other: dict | None = None, seed: int = 1) -> dict:
    """The package `modules` ({module: (B, A)}) changed the way a copier might change it. A change that doubles the
    rank doubles B as well, as the scale alpha/r halves: the update is the one described."""
    rng = np.random.default_rng([seed, 0xC0])   # never the numbers of random_lora(seed)
    out = {}
    for module, (b, a) in modules.items():
        r = a.shape[0]
        if how == "scale":
            out[module] = (b * t, a)
        elif how == "module_scale":  # each module by its own factor, from 1/t to t
            out[module] = (b * float(np.exp(rng.uniform(-np.log(t), np.log(t)))), a)
        elif how == "pad":  # twice the rank, the new components adding nothing
            out[module] = (np.hstack([2 * b, np.zeros_like(b)]),
                           np.vstack([a, rng.standard_normal(a.shape).astype(a.dtype)]))
        elif how == "reorder":
            order = rng.permutation(r)
            out[module] = (b[:, order], a[order])
        elif how == "refactor":  # B Q and Q^-1 A: the same product
            q = rng.standard_normal((r, r)).astype(np.float32) + 3 * np.eye(r, dtype=np.float32)
            out[module] = (b @ q, np.linalg.solve(q, a).astype(np.float32))
        elif how == "noise":  # plus random changes t times its own size, module by module
            bn = rng.standard_normal((b.shape[0], r)).astype(np.float32)
            an = rng.standard_normal((r, a.shape[1])).astype(np.float32)
            out[module] = (np.hstack([2 * b, 2 * bn * (t * size(b, a) / size(bn, an))]), np.vstack([a, an]))
        elif how == "noise_a":  # noise on A alone, t of A's own size
            out[module] = (b, a + rng.standard_normal(a.shape).astype(np.float32) * float(np.linalg.norm(a)) * t
                           / a.size ** 0.5)
        elif how == "merge":  # t of this package and 1 - t of the other
            bo, ao = other[module]
            out[module] = (np.hstack([2 * t * b, 2 * (1 - t) * bo]), np.vstack([a, ao]))
        elif how == "drop":  # the attention modules only
            if "self_attn" in module:
                out[module] = (b, a)
        else:
            raise ValueError(how)
    return out


def blend(parts: list) -> dict:
    """An even mix of several packages: the rank grows by their number, which the scale alpha/r divides by."""
    return {m: (np.hstack([p[m][0] for p in parts]), np.vstack([p[m][1] for p in parts])) for m in parts[0]}


@pytest.fixture
def gate(tmp_path):
    return duplicates.Gate(tmp_path / "sketches", CONTRACT, SECRET)


class Tables:
    """The two tables a validator keeps for the gate, and a way to check a package into them."""

    def __init__(self, gate, tmp_path):
        self.gate, self.tmp, self.prints, self.copies = gate, tmp_path, {}, {}

    def check(self, label: str, modules: dict, hotkey: str, block: int, **saved) -> list:
        folder = lora_package(self.tmp / label, modules, **saved)
        return self.gate.check(self.prints, self.copies, name_of(label), folder, hotkey, block)


@pytest.fixture
def tables(gate, tmp_path):
    return Tables(gate, tmp_path)


def test_packages_trained_apart_are_not_copies(tables):
    for i in range(8):
        assert tables.check(f"own{i}", random_lora(100 + i, modules=WIDER), f"hotkey{i}", 10 + i) == []
    assert tables.copies == {}
    sketches = [tables.gate.load(name_of(f"own{i}")) for i in range(8)]
    for new, old in itertools.permutations(sketches, 2):
        alone, similar, contained = duplicates.measures(new, [old])
        assert alone[0] < 0.05 and abs(similar[0]) < 0.1 and abs(contained[0]) < 0.1


CHANGES = [("scale", 3.0), ("scale", 0.3), ("module_scale", 4.0), ("pad", 0), ("reorder", 0), ("refactor", 0),
           ("noise", 0.5), ("noise", 1.0), ("noise", 2.0), ("noise", 3.0), ("noise", 5.0), ("noise_a", 1.0),
           ("drop", 0)]


@pytest.mark.parametrize("how,t", CHANGES)
def test_an_altered_copy_is_found(tables, how, t):
    original = random_lora(1)
    assert tables.check("original", original, "alice", 10) == []
    assert tables.check("copy", altered(original, how, t), "bob", 20) == [name_of("copy")]
    found = tables.copies[name_of("copy")]
    assert found["of"] == name_of("original") and found["hotkey"] == "alice"


@pytest.mark.parametrize("strength,t", [(0.8, 1.0), (0.65, 0.5), (0.65, 1.5)])
def test_a_weakened_copy_with_noise_added_is_found(tables, strength, t):
    """`strength` of the original, plus random changes t times the original's size."""
    original = random_lora(15, modules=WIDER)
    tables.check("original", original, "alice", 10)
    weaker = altered(original, "scale", strength)
    assert tables.check("copy", altered(weaker, "noise", t / strength), "bob", 20) == [name_of("copy")]
    assert tables.copies[name_of("copy")]["containment"] == pytest.approx(strength, abs=0.1)


@pytest.mark.parametrize("saved", [{"dtype": "F16"}, {"dtype": "F32"}, {"alpha": 64}, {"use_rslora": True}])
def test_the_same_weights_saved_or_configured_otherwise_are_a_copy(tables, saved):
    original = random_lora(2)
    tables.check("original", original, "alice", 10)
    assert tables.check("copy", original, "bob", 20, **saved) == [name_of("copy")]


def test_mixes_of_earlier_packages_are_found(tables):
    first, second, third = random_lora(3), random_lora(4), random_lora(5)
    tables.check("first", first, "alice", 10)
    tables.check("second", second, "carol", 11)
    tables.check("third", third, "dave", 12)
    assert tables.check("half", altered(first, "merge", 0.5, second), "bob", 20) == [name_of("half")]
    # a third of each: no one of them explains half of it, the three together explain it all
    mix = blend([first, second, third])
    assert tables.check("thirds", mix, "erin", 21) == [name_of("thirds")]
    assert tables.copies[name_of("thirds")]["explained"] > 0.9
    sketch = tables.gate.load(name_of("thirds"))
    alone, _, _ = duplicates.measures(sketch, [tables.gate.load(name_of(n)) for n in ("first", "second", "third")])
    assert max(alone) < 0.5
    # mostly someone else's package, a little of one's own
    assert tables.check("mostly", altered(first, "merge", 0.75, random_lora(6)), "frank", 22) == [name_of("mostly")]


def test_the_earliest_commitment_keeps_its_package_when_it_is_read_later(tables):
    original = random_lora(7)
    assert tables.check("copy", altered(original, "noise", 0.5), "bob", 20) == []   # nothing earlier known yet
    assert tables.check("original", original, "alice", 10) == [name_of("copy")]     # read later, committed first
    assert name_of("original") not in tables.copies
    assert tables.copies[name_of("copy")]["hotkey"] == "alice"


def test_a_hotkey_may_build_on_its_own_package(tables):
    original = random_lora(8)
    tables.check("first", original, "alice", 10)
    assert tables.check("second", altered(original, "noise", 0.3), "alice", 20) == []
    assert tables.check("third", altered(original, "scale", 2.0), "bob", 30) == [name_of("third")]


def test_a_copy_is_never_the_original_of_another(tables):
    original = random_lora(9)
    tables.check("original", original, "alice", 10)
    tables.check("copy", altered(original, "noise", 0.5), "bob", 20)
    assert tables.check("copy of the copy", altered(original, "noise", 0.5, seed=2), "carol", 30) == [
        name_of("copy of the copy")]
    assert tables.copies[name_of("copy of the copy")]["of"] == name_of("original")


def root(copies: dict, name: str) -> str:
    while name in copies:
        name = copies[name]["of"]
    return name


@pytest.mark.parametrize("original_first", [True, False])
def test_ten_hotkeys_with_altered_copies_of_one_package_are_all_refused(tables, original_first):
    """Ten hotkeys each commit a differently altered copy of one package, in whatever order they are read. Without the
    check each would be evaluated as a package of its own; with it, only the original is."""
    leader = random_lora(10)
    changes = [("scale", 1.5), ("module_scale", 3.0), ("pad", 0), ("refactor", 0), ("reorder", 0), ("noise", 0.5),
               ("noise", 1.5), ("noise", 3.0), ("noise_a", 1.0), ("merge", 0.75)]
    copies = {f"copy{i}": altered(leader, how, t, random_lora(200 + i), seed=i) for i, (how, t) in enumerate(changes)}
    if original_first:
        tables.check("leader", leader, "alice", 10)
    for i, (label, modules) in enumerate(copies.items()):
        tables.check(label, modules, f"copier{i}", 20 + i, fill=i + 1)
    if not original_first:
        tables.check("leader", leader, "alice", 10)
    assert set(tables.copies) == {name_of(label) for label in copies}
    assert all(root(tables.copies, name) == name_of("leader") for name in tables.copies)
    scored = [name for name in tables.prints if name not in tables.copies]
    assert scored == [name_of("leader")]   # eleven packages committed, one evaluated


def test_a_package_that_changes_nothing_copies_nothing(tables):
    original = random_lora(11)
    nothing = {m: (np.zeros_like(b), a) for m, (b, a) in original.items()}
    assert tables.check("nothing", nothing, "alice", 10) == []
    assert tables.check("original", original, "bob", 20) == []
    assert tables.check("nothing again", nothing, "carol", 30) == []


def test_weights_that_are_not_numbers_stop_the_check_and_decide_nothing(tables):
    original = random_lora(12)
    broken = {m: (b.copy(), a.copy()) for m, (b, a) in original.items()}
    next(iter(broken.values()))[1][0, 0] = np.nan   # the package check refuses such a package before this one runs
    with pytest.raises(ValueError, match="not a finite number"):
        tables.check("broken", broken, "alice", 10)
    assert tables.prints == {} and tables.copies == {}
    assert tables.check("original", original, "bob", 20) == []


def test_a_check_that_fails_decides_nothing_and_can_run_again(tables, monkeypatch):
    original = random_lora(14)
    tables.check("original", original, "alice", 10)
    copy, decided = altered(original, "scale", 2.0), (dict(tables.prints), dict(tables.copies))

    def failing(new, earlier):
        raise MemoryError("no room")
    monkeypatch.setattr(duplicates, "verdict", failing)   # fails once the copy is sketched and kept
    with pytest.raises(MemoryError):
        tables.check("copy", copy, "bob", 20)
    assert (tables.prints, tables.copies) == decided
    monkeypatch.undo()
    assert tables.check("copy", copy, "bob", 20) == [name_of("copy")]


def test_sketches_are_kept_across_restarts_and_drawn_from_the_secret(tables, tmp_path):
    original = random_lora(13)
    tables.check("original", original, "alice", 10)
    tables.gate = duplicates.Gate(tmp_path / "sketches", CONTRACT, SECRET)    # a new process, the same state
    assert tables.check("copy", altered(original, "scale", 2.0), "bob", 20) == [name_of("copy")]
    kept = tables.gate.load(name_of("original"))
    other = duplicates.Gate(tmp_path / "sketches", CONTRACT, "another secret")
    assert other.folder != tables.gate.folder
    drawn = duplicates.fingerprint(tmp_path / "original", CONTRACT, "another secret")
    assert not np.allclose(drawn[0].astype(np.float32), kept[0].astype(np.float32), atol=0.05)
    again = duplicates.fingerprint(tmp_path / "original", CONTRACT, SECRET)
    assert np.array_equal(again[0], kept[0]) and np.array_equal(again[1], kept[1])


def test_a_package_is_checked_once_and_must_be_a_package_hash(tables, monkeypatch):
    original = random_lora(14)
    tables.check("original", original, "alice", 10)
    monkeypatch.setattr(duplicates, "fingerprint", lambda *a: pytest.fail("sketched twice"))
    assert tables.gate.check(tables.prints, tables.copies, name_of("original"), tables.tmp / "original", "alice",
                             30) == []
    with pytest.raises(ValueError):
        tables.gate.check(tables.prints, tables.copies, "../original", tables.tmp / "original", "alice", 30)
