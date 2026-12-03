import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from songe.models import ModelRef, origin, trainable_base
from tests.crossplatform_helpers import fake_platform

gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")

NORM = np.arange(32, dtype=np.float32) / 8  # exact in bf16


def quant(path, *, architecture="qwen35", repos=(), norm=NORM):
    writer = gguf.GGUFWriter(path, architecture)
    writer.add_file_type(15)
    writer.add_uint32("general.base_model.count", len(repos))
    for i, repo in enumerate(repos):
        writer.add_string(
            f"general.base_model.{i}.repo_url", f"https://huggingface.co/{repo}"
        )
    writer.add_tensor("output_norm.weight", norm)
    writer.add_tensor("blk.0.attn_q.weight", np.ones((32, 32), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def safetensors(tensors):
    header, data = {}, b""
    for name, values in tensors.items():
        raw = (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        raw = raw.tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(values.shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + data


def hub(repos, asked=None):
    """A Hugging Face hub with one shard per repository; only range reads."""

    def handler(request):
        if asked is not None:
            asked.append(str(request.url))
        path = request.url.path
        if path.startswith("/api/models/"):
            repo = path.removeprefix("/api/models/")
            if repo not in repos:
                return httpx.Response(401)
            return httpx.Response(
                200,
                json={
                    "sha": "c0ffee" * 6,
                    "siblings": [
                        {"rfilename": "model.safetensors", "size": 54 * 10**9},
                        {"rfilename": "config.json", "size": 2000},
                    ],
                },
            )
        repo, _, rest = path.lstrip("/").partition("/resolve/")
        blob = repos[repo]
        start, end = map(int, request.headers["range"].removeprefix("bytes=").split("-"))
        return httpx.Response(206, content=blob[start : end + 1])

    return httpx.MockTransport(handler)


def test_candidates_read_what_the_gguf_names(tmp_path):
    path = quant(tmp_path / "q.gguf", repos=["Qwen/Qwen3.8-27B", "unsloth/Qwen3.8-27B"])
    reader = gguf.GGUFReader(path)
    assert origin.candidates(reader) == ["Qwen/Qwen3.8-27B", "unsloth/Qwen3.8-27B"]


def test_original_weights_are_the_ones_whose_norm_matches(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    # The card names the pretrained model first; its norm differs. Qwen3.5
    # and later store 1 + w in GGUF.
    path = quant(
        tmp_path / "q.gguf",
        repos=["Org/Model-Base", "Org/Gated", "Org/Model"],
        norm=NORM + 1,
    )
    layer = {"model.layers.0.input_layernorm.weight": NORM}
    repos = {
        "Org/Model-Base": safetensors(layer | {"model.norm.weight": NORM / 2}),
        "Org/Model": safetensors(layer | {"model.norm.weight": NORM}),
    }
    found = origin.original_weights(path, transport=hub(repos))
    assert found == origin.Origin("Org/Model", "c0ffee" * 6, 54 * 10**9)

    del repos["Org/Model"]
    assert origin.original_weights(path, transport=hub(repos)) is None


def test_no_named_repository_asks_nothing(tmp_path):
    asked = []
    path = quant(tmp_path / "q.gguf")
    assert origin.original_weights(path, transport=hub({}, asked)) is None
    assert asked == []


def test_once_chosen_a_gguf_trains_on_its_original_weights_without_dequantizing(
    tmp_path, monkeypatch
):
    import songe.models.convert as conversion

    platform = fake_platform(tmp_path / "data")
    source = quant(tmp_path / "Qwen3.8-27B-UD-Q4_K_M.gguf", repos=["Qwen/Qwen3.8-27B"])
    ref = ModelRef("llamacpp", "q", "gguf", source, "qwen35")
    snapshot = tmp_path / "hub/snapshots/rev"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    found = origin.Origin("Qwen/Qwen3.8-27B", "rev", 10)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace())
    monkeypatch.setattr(origin, "original_weights", lambda path: found)
    monkeypatch.setattr(origin, "download", lambda o: snapshot)
    monkeypatch.setattr(origin, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(
        conversion.shutil, "disk_usage", lambda path: SimpleNamespace(free=2**40)
    )

    def runner(argv, **kwargs):
        raise AssertionError("the GGUF was dequantized")

    assert trainable_base(ref, "torch", platform, runner=runner, download=True) == snapshot
    # Known from then on: no second look at the hub.
    monkeypatch.setattr(origin, "original_weights", lambda path: 1 / 0)
    assert trainable_base(ref, "torch", platform, runner=runner) == snapshot


def unreadable(monkeypatch, architecture="qwen35"):
    def load_gguf_checkpoint(path, return_tensors=False):
        raise ValueError(f"GGUF model with architecture {architecture} is not supported yet.")

    reader = SimpleNamespace(load_gguf_checkpoint=load_gguf_checkpoint)
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(modeling_gguf_pytorch_utils=reader)
    )
    monkeypatch.setitem(sys.modules, "transformers.modeling_gguf_pytorch_utils", reader)


def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("contacted the hub")

    monkeypatch.setattr(origin, "original_weights", refuse)
    monkeypatch.setattr(origin, "download", refuse)
    monkeypatch.setattr(httpx.Client, "send", refuse)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace())


def test_by_default_nothing_contacts_the_hub_and_the_panel_offers_the_download(
    tmp_path, monkeypatch
):
    from songe import wording

    no_network(monkeypatch)
    unreadable(monkeypatch)
    platform = fake_platform(tmp_path / "data")
    source = quant(tmp_path / "Qwen3.8-27B-UD-Q4_K_M.gguf", repos=["Qwen/Qwen3.8-27B"])
    ref = ModelRef("llamacpp", "songe/Qwen3.8-27B-UD-Q4_K_M.gguf", "gguf", source, "qwen35")
    with pytest.raises(ValueError) as offered:
        trainable_base(ref, "torch", platform, runner=lambda *a, **k: 1 / 0)
    # The offer says where the download comes from, not just "download".
    assert str(offered.value).startswith(
        "train from Qwen/Qwen3.8-27B · about 0 GB download from Hugging Face"
    )
    assert str(offered.value).endswith("songe models Qwen3.8-27B-UD download")
    problem = wording.model_problem({"support": "unsupported", "reason": str(offered.value)})
    assert problem.startswith("Train from Qwen/Qwen3.8-27B")


def test_by_default_a_readable_gguf_is_dequantized_as_before(tmp_path, monkeypatch):
    no_network(monkeypatch)
    monkeypatch.setitem(sys.modules, "transformers.modeling_gguf_pytorch_utils", None)
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=2**40))
    platform = fake_platform(tmp_path / "data")
    source = quant(tmp_path / "q.gguf", architecture="llama", repos=["Org/Model"])
    ref = ModelRef("llamacpp", "q", "gguf", source, "llama")
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv)
        out = Path(argv[-1])
        (out / "config.json").write_text("{}", encoding="utf-8")
        (out / "model.safetensors").write_bytes(b"dense")

    assert trainable_base(ref, "torch", platform, runner=runner).name.endswith("-bf16")
    assert len(calls) == 1


async def test_the_scheduler_downloads_only_once_chosen_and_before_measuring(
    tmp_path, monkeypatch
):
    # The memory guard samples the machine while it measures: a 55 GB
    # download inside it stopped the Dream three times in a row.
    import songe.artifacts.storage as storage
    from songe.schedule import Scheduler

    source = quant(tmp_path / "Qwen3.8-27B-UD-Q4_K_M.gguf", repos=["Qwen/Qwen3.8-27B"])
    snapshot = tmp_path / "hub/snapshots/rev"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(storage, "artifact_root", lambda config, store: tmp_path / "art")
    chosen = {}
    learner = SimpleNamespace(get=chosen.get)
    owner = SimpleNamespace(
        config=SimpleNamespace(model_ref={"path": str(source), "format": "gguf"}, model_key="q"),
        store=SimpleNamespace(root=tmp_path, scoped=lambda key: learner),
        reason="",
    )
    no_network(monkeypatch)
    await Scheduler.fetch_original(owner)  # not chosen: nothing asked

    downloads = []
    monkeypatch.setattr(
        origin, "original_weights", lambda path: origin.Origin("Qwen/Qwen3.8-27B", "rev", 10)
    )
    monkeypatch.setattr(
        origin, "download", lambda o, progress=None: downloads.append(o) or snapshot
    )
    monkeypatch.setattr(origin, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=2**40))
    chosen["download_original"] = True
    await Scheduler.fetch_original(owner)
    assert len(downloads) == 1
    assert owner.reason.startswith("Downloaded Qwen/Qwen3.8-27B from Hugging Face")

    # The measuring child then starts from them without a download.
    monkeypatch.setattr(origin, "original_weights", lambda path: 1 / 0)
    ref = ModelRef("llamacpp", "q", "gguf", source, "qwen35")
    platform = fake_platform(tmp_path / "data")
    got = trainable_base(
        ref, "torch", platform, runner=lambda *a, **k: 1 / 0, artifact_directory=tmp_path / "art"
    )
    assert got == snapshot and len(downloads) == 1


# songe models <model> download: what is about to happen, then a yes.

PLAN = {
    "repo": "Qwen/Qwen3.8-27B",
    "bytes": 54 * 10**9,
    "gguf": "Qwen3.8-27B-UD-Q4_K_M.gguf",
    "folder": "/hf/hub",
    "free": 120 * 10**9,
    "needed": 54 * 10**9,
    "room": True,
    "token": True,
}


def test_the_plan_is_read_from_the_file_with_the_destination_and_its_free_space(
    tmp_path, monkeypatch
):
    no_network(monkeypatch)
    source = quant(tmp_path / "Qwen3.8-27B-UD-Q4_K_M.gguf", repos=["Qwen/Qwen3.8-27B"])
    monkeypatch.setattr(origin, "cache_dir", lambda: tmp_path / "hub")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    usage = SimpleNamespace(free=80 * 10**9, total=10**12)
    monkeypatch.setattr("shutil.disk_usage", lambda path: usage)
    from songe.models.convert import download_plan

    plan = download_plan(source)
    assert plan["repo"] == "Qwen/Qwen3.8-27B"
    assert plan["gguf"] == source.name and plan["folder"] == str(tmp_path / "hub")
    assert plan["free"] == usage.free and plan["token"] and plan["room"]

    usage.free = 0
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "nohome"))
    plan = download_plan(source)
    assert not plan["room"] and not plan["token"] and plan["needed"] > plan["bytes"]

    with pytest.raises(ValueError, match="names no original weights"):
        download_plan(quant(tmp_path / "plain.gguf"))


def test_the_notice_says_what_how_big_from_where_with_which_login_and_into_where():
    from songe import wording

    text = wording.original_download_notice(PLAN)
    assert text.startswith(
        "This downloads Qwen/Qwen3.8-27B (about 54 GB) from Hugging Face"
        " (huggingface.co), using your Hugging Face login, into /hf/hub."
        " 120 GB free there. Songe will train from it instead of"
        " Qwen3.8-27B-UD-Q4_K_M.gguf."
    )
    assert "without a Hugging Face login" in wording.original_download_notice(
        PLAN | {"token": False}
    )


def download_command(monkeypatch, plan, *, tty, answer=None):
    from songe import cli

    calls = []

    def control(self, action, **payload):
        calls.append(action)
        return dict(plan) if action == "download_plan" else {"ok": True}

    monkeypatch.setattr(cli.LocalClient, "control", control)
    monkeypatch.setattr(cli.LocalClient, "snapshot", lambda self: {"models": []})
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: tty)
    prompts = []

    def ask(prompt):
        if answer is None:
            pytest.fail("must not ask")
        prompts.append(prompt)
        return answer

    monkeypatch.setattr("builtins.input", ask)
    return cli, calls, prompts


def download_args(tmp_path):
    return ["--data-dir", str(tmp_path / "data"), "models", "Qwen3.8-27B-UD", "download"]


@pytest.mark.parametrize("answer", ["", "n", "no"])
def test_download_asks_first_and_no_is_the_default(tmp_path, monkeypatch, capsys, answer):
    cli, calls, prompts = download_command(monkeypatch, PLAN, tty=True, answer=answer)
    assert cli.main(download_args(tmp_path)) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "This downloads Qwen/Qwen3.8-27B (about 54 GB) from Hugging Face" in out
    assert prompts == ["Continue? (y/N) "]
    assert calls == ["download_plan"]  # nothing chosen, nothing downloaded
    assert "Nothing downloaded" in out


def test_download_goes_ahead_on_yes(tmp_path, monkeypatch):
    cli, calls, _ = download_command(monkeypatch, PLAN, tty=True, answer="y")
    assert cli.main(download_args(tmp_path)) == 0
    assert calls == ["download_plan", "download_original"]


def test_download_without_a_terminal_needs_yes(tmp_path, monkeypatch, capsys):
    cli, calls, _ = download_command(monkeypatch, PLAN, tty=False)
    assert cli.main(download_args(tmp_path)) == 1
    assert "--yes" in capsys.readouterr().err
    assert calls == ["download_plan"]
    assert cli.main(download_args(tmp_path) + ["--yes"]) == 0
    assert calls[-1] == "download_original"


def test_download_refuses_up_front_without_room(tmp_path, monkeypatch, capsys):
    full = PLAN | {"room": False, "free": 10 * 10**9, "needed": 56 * 10**9}
    cli, calls, _ = download_command(monkeypatch, full, tty=True)
    for extra in ([], ["--yes"]):
        assert cli.main(download_args(tmp_path) + extra) == 1
        err = " ".join(capsys.readouterr().err.split())
        assert "Not enough free space to download Qwen/Qwen3.8-27B" in err
        assert "56 GB needed in /hf/hub, 10 GB free there" in err
    assert calls == ["download_plan", "download_plan"]


async def test_the_download_shows_its_progress_and_how_it_ended(tmp_path, monkeypatch):
    import songe.artifacts.storage as storage
    from songe import wording
    from songe.schedule import Scheduler

    source = quant(tmp_path / "Qwen3.8-27B-UD-Q4_K_M.gguf", repos=["Qwen/Qwen3.8-27B"])
    snapshot = tmp_path / "hub/snapshots/rev"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(storage, "artifact_root", lambda config, store: tmp_path / "art")
    events, seen = [], []
    learner = SimpleNamespace(
        get={"download_original": True}.get,
        event=lambda stage, text: events.append((stage, text)),
    )
    owner = SimpleNamespace(
        config=SimpleNamespace(model_ref={"path": str(source), "format": "gguf"}, model_key="q"),
        store=SimpleNamespace(root=tmp_path, scoped=lambda key: learner),
        reason="",
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace())
    found = origin.Origin("Qwen/Qwen3.8-27B", "rev", 54 * 10**9)
    monkeypatch.setattr(origin, "original_weights", lambda path: found)
    monkeypatch.setattr(origin, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "shutil.disk_usage", lambda path: SimpleNamespace(free=2**40, total=2**41)
    )

    def stopped(o, progress=None):
        progress(12 * 10**9)
        seen.append(owner.reason)
        raise OSError("connection reset")

    monkeypatch.setattr(origin, "download", stopped)
    await Scheduler.fetch_original(owner)
    assert seen == ["Downloading Qwen/Qwen3.8-27B from Hugging Face · 12 of 54 GB"]
    assert wording.status_copy({"activity": {"now": seen[0]}}) == (
        "Downloading Qwen/Qwen3.8-27B from Hugging Face",
        "12 of 54 GB",
    )
    assert ("download", seen[0]) in events
    assert events[-1] == (
        "download",
        "Download of Qwen/Qwen3.8-27B from Hugging Face stopped · connection reset",
    )

    events.clear()
    monkeypatch.setattr(origin, "download", lambda o, progress=None: snapshot)
    await Scheduler.fetch_original(owner)
    assert events[-1] == (
        "download",
        "Downloaded Qwen/Qwen3.8-27B from Hugging Face · 54 GB · training starts from it",
    )


def test_now_says_the_download_plainly(config, store):
    from songe.models import registry
    from songe.status import activity

    registry.migrate(config, store)
    registry.set_learning(store, config.base_identifier, "all")
    registry.support(store, config.base_identifier, "pending")
    models = registry.summaries(config, store)
    worker = SimpleNamespace(
        active_model=config.base_identifier,
        reason="Downloading Qwen/Qwen3.8-27B from Hugging Face · 12 of 54 GB",
        idle_threshold_seconds=600,
        last_traffic=0,
        process=None,
    )
    result = activity(config, store, worker, None, models, live=True)
    assert result["now"] == "Downloading Qwen/Qwen3.8-27B from Hugging Face · 12 of 54 GB"


def test_flow_keeps_one_progress_line(tmp_path):
    from songe.log import Store

    store = Store(tmp_path)
    for done in (4, 12, 20):
        store.event("download", f"Downloading Org/M from Hugging Face · {done} of 54 GB")
    lines = [e["text"] for e in store.events(10, every_model=True)]
    assert lines == ["Downloading Org/M from Hugging Face · 20 of 54 GB"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://huggingface.co/Qwen/Qwen3-8B.git", "Qwen/Qwen3-8B"),
        ("https://www.huggingface.co/Qwen/Qwen3-8B/tree/main", "Qwen/Qwen3-8B"),
        ("HTTPS://HuggingFace.co/models/Qwen/Qwen3-8B?download=true#readme", "Qwen/Qwen3-8B"),
        ("http://hf.co/Qwen/Qwen3-8B/", "Qwen/Qwen3-8B"),
        ("hf.co/Qwen/Qwen3-8B.git", "Qwen/Qwen3-8B"),
        ("Qwen/Qwen3-8B.git", "Qwen/Qwen3-8B"),
        ("https://huggingface.co/datasets/Org/Dataset", None),
        ("https://huggingface.co/spaces/Org/Demo", None),
        ("https://github.com/ggml-org/llama.cpp", None),
        ("../evil", None),
    ],
)
def test_repo_parses_hf_url_variants_and_rejects_non_model_urls(raw, expected):
    assert origin._repo(raw) == expected
