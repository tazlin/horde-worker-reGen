"""Tests for the `horde-benchmark soak` subcommand (the standalone before/after soak driver)."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from loguru import logger

from horde_worker_regen.benchmark.cli import main
from horde_worker_regen.benchmark.soak import (
    OPERATOR_THROUGHPUT_BRIDGE_FIELDS,
    SEQUENCE_FILE_MIXES,
    SOAK_MIXES,
    build_soak_mix_scenario,
    operator_throughput_overrides,
    strip_auxiliary_references,
)
from horde_worker_regen.process_management.simulation._canned_scenarios import SoakDrawOrder

_BUILT_IN_MIXES = tuple(mix for mix in SOAK_MIXES if mix not in SEQUENCE_FILE_MIXES)
"""The mixes that build their own jobs, and so do not need a sequence file."""

_SEQUENCE: list[dict[str, object]] = [
    {"model": "Krea2-Turbo_fp8", "width": 1024, "height": 1024, "steps": 8, "count": 3},
    {"model": "WAI-NSFW-illustrious-SDXL", "width": 832, "height": 1216, "steps": 25, "lora_names": ["101", "102"]},
    {"model": "Krea2-Turbo_fp8", "width": 1024, "height": 1024, "steps": 8, "lora_names": ["103"], "count": 2},
]
"""A valid sequence with a run of one model, a break and a second run, with LoRAs on the last two elements."""


def _make_out_dir(out_dir: Path) -> None:
    """Create the run directory without the log setup that normally creates it."""
    out_dir.mkdir(parents=True, exist_ok=True)


def _write_sequence(directory: Path, sequence: object) -> Path:
    """Write *sequence* as a JSON sequence file and return its path."""
    path = directory / "sequence.json"
    path.write_text(json.dumps(sequence), encoding="utf-8")
    return path


class TestSoakMixSelection:
    """`--mix` picks a named mix and `--no-loras` strips its auxiliary references."""

    def test_every_mix_is_offered(self) -> None:
        """The CLI choices are the mixes the builders implement, production cadence first."""
        assert SOAK_MIXES == ("production_replay", "lora_storm", "whole_card_streak", "scripted")

    @pytest.mark.parametrize("mix", _BUILT_IN_MIXES)
    def test_scenario_is_a_soak_named_after_its_mix(self, mix: str) -> None:
        """Each mix builds a soak scenario carrying its own name as the scenario id."""
        scenario = build_soak_mix_scenario(mix, soak_seconds=42.0)  # type: ignore[arg-type]

        assert scenario.name == mix
        assert scenario.soak_seconds == 42.0
        assert scenario.image_jobs

    def test_production_replay_is_the_default_mix(self) -> None:
        """The default arm replays production cadence rather than the adversarial storm."""
        assert SOAK_MIXES[0] == "production_replay"

    @pytest.mark.parametrize("mix", _BUILT_IN_MIXES)
    def test_no_loras_strips_every_auxiliary_reference(self, mix: str) -> None:
        """Stripping removes LoRA and TI references while leaving the traffic shape intact."""
        full = build_soak_mix_scenario(mix, soak_seconds=42.0)  # type: ignore[arg-type]
        stripped = build_soak_mix_scenario(  # type: ignore[arg-type]
            mix,
            soak_seconds=42.0,
            include_auxiliary_references=False,
        )

        assert any(spec.lora_names for spec in full.image_jobs)
        assert not any(spec.lora_names or spec.ti_names for spec in stripped.image_jobs)
        assert [spec.model for spec in stripped.image_jobs] == [spec.model for spec in full.image_jobs]
        assert [spec.count for spec in stripped.image_jobs] == [spec.count for spec in full.image_jobs]
        assert [spec.post_processing for spec in stripped.image_jobs] == [
            spec.post_processing for spec in full.image_jobs
        ]

    def test_supplied_reference_pools_reach_the_templates(self) -> None:
        """Operator-supplied pools replace the synthetic default names a real-mode run cannot resolve."""
        shared = [f"real-shared-{index}" for index in range(3)]
        unique = [f"real-unique-{index}" for index in range(8)]

        scenario = build_soak_mix_scenario(
            "production_replay",
            soak_seconds=42.0,
            shared_lora_references=shared,
            unique_lora_references=unique,
        )

        referenced = {name for spec in scenario.image_jobs for name in spec.lora_names}
        assert referenced
        assert referenced <= set(shared) | set(unique)

    def test_undersized_supplied_pools_are_rejected(self) -> None:
        """A partial pool fails fast rather than building a mix that measures the failure path."""
        with pytest.raises(ValueError, match="at least 3 shared and 8 unique"):
            build_soak_mix_scenario("lora_storm", soak_seconds=42.0, shared_lora_references=["only-one"])

    def test_whole_card_streak_reads_the_shared_pool_only(self) -> None:
        """The streak mix takes its LoRAs from the shared pool and ignores a supplied unique pool."""
        shared = [f"real-shared-{index}" for index in range(3)]

        scenario = build_soak_mix_scenario(
            "whole_card_streak",
            soak_seconds=42.0,
            shared_lora_references=shared,
            unique_lora_references=["real-unique-0"],
        )

        referenced = {name for spec in scenario.image_jobs for name in spec.lora_names}
        assert referenced == set(shared)

    def test_lora_is_version_marks_every_lora_spec(self) -> None:
        """`lora_is_version` marks each LoRA-bearing spec, and LoRA-free specs keep the default."""
        scenario = build_soak_mix_scenario(
            "whole_card_streak",
            soak_seconds=42.0,
            shared_lora_references=["101", "102", "103"],
            lora_is_version=True,
        )

        assert all(spec.lora_is_version for spec in scenario.image_jobs if spec.lora_names)
        assert not any(spec.lora_is_version for spec in scenario.image_jobs if not spec.lora_names)
        templates, _ = scenario.to_soak_templates()
        assert all(entry.is_version for template in templates for entry in template.loras)

    def test_a_mix_without_a_branch_is_refused(self) -> None:
        """A mix name that does not have a builder raises instead of building another mix under that name."""
        with pytest.raises(AssertionError, match="unbuilt_mix"):
            build_soak_mix_scenario("unbuilt_mix", soak_seconds=1.0)  # type: ignore[arg-type]

    def test_stripping_is_idempotent(self) -> None:
        """Stripping an already-stripped scenario is a no-op, so a doubled pass cannot lose templates."""
        once = strip_auxiliary_references(build_soak_mix_scenario("lora_storm", soak_seconds=1.0))
        twice = strip_auxiliary_references(once)

        assert twice.image_jobs == once.image_jobs


class TestScriptedMixReferences:
    """The LoRA flags apply to the references named by the sequence file."""

    def test_no_loras_strips_the_file_references(self, tmp_path: Path) -> None:
        """Stripping removes the file's LoRA and TI references and keeps its models and run lengths."""
        sequence = [*_SEQUENCE, {"model": "WAI-NSFW-illustrious-SDXL", "ti_names": ["104"]}]

        scenario = build_soak_mix_scenario(
            "scripted",
            soak_seconds=1.0,
            sequence_file=_write_sequence(tmp_path, sequence),
            include_auxiliary_references=False,
        )

        assert not any(spec.lora_names or spec.ti_names for spec in scenario.image_jobs)
        assert [spec.model for spec in scenario.image_jobs] == [element["model"] for element in sequence]
        assert [spec.count for spec in scenario.image_jobs] == [3, 1, 2, 1]
        assert scenario.soak_order is SoakDrawOrder.SEQUENCE

    def test_lora_is_version_marks_the_file_references(self, tmp_path: Path) -> None:
        """`lora_is_version` marks each element with a LoRA and leaves the others as they are."""
        scenario = build_soak_mix_scenario(
            "scripted",
            soak_seconds=1.0,
            sequence_file=_write_sequence(tmp_path, _SEQUENCE),
            lora_is_version=True,
        )

        assert [spec.lora_is_version for spec in scenario.image_jobs] == [False, True, True]

    def test_the_lora_pools_are_not_read(self, tmp_path: Path) -> None:
        """Supplied pools do not change the file's references, and a pool of any size is accepted."""
        scenario = build_soak_mix_scenario(
            "scripted",
            soak_seconds=1.0,
            sequence_file=_write_sequence(tmp_path, _SEQUENCE),
            shared_lora_references=["shared"],
            unique_lora_references=["unique"],
        )

        assert [spec.lora_names for spec in scenario.image_jobs] == [[], ["101", "102"], ["103"]]


class TestOperatorThroughputOverrides:
    """The soak includes the operator's throughput-shaping config and nothing else."""

    def test_only_throughput_fields_present_in_the_file_are_carried(self, tmp_path: Path) -> None:
        """Fields outside the throughput set are ignored, and absent fields are not defaulted in."""
        config = tmp_path / "bridgeData.yaml"
        config.write_text(
            "api_key: secret\n"
            "dreamer_name: some-worker\n"
            "max_power: 64\n"
            "max_threads: 2\n"
            "queue_size: 3\n"
            "unload_models_from_vram_often: false\n"
            "models_to_load:\n"
            "  - ALL\n",
            encoding="utf-8",
        )

        overrides = operator_throughput_overrides(config)

        assert overrides == {"max_threads": 2, "queue_size": 3, "unload_models_from_vram_often": False}

    def test_workload_owned_fields_are_never_carried(self) -> None:
        """`max_power` and the model set come from the mix; carrying them could make its jobs ineligible."""
        assert "max_power" not in OPERATOR_THROUGHPUT_BRIDGE_FIELDS
        assert "models_to_load" not in OPERATOR_THROUGHPUT_BRIDGE_FIELDS
        assert "allow_post_processing" not in OPERATOR_THROUGHPUT_BRIDGE_FIELDS

    def test_missing_config_yields_no_overrides(self, tmp_path: Path) -> None:
        """A soak without a readable config still runs, on harness defaults."""
        assert operator_throughput_overrides(tmp_path / "absent.yaml") == {}

    def test_malformed_config_yields_no_overrides(self, tmp_path: Path) -> None:
        """An unreadable config degrades the run's fidelity rather than failing it."""
        config = tmp_path / "bridgeData.yaml"
        config.write_text("max_threads: [unclosed\n", encoding="utf-8")

        assert operator_throughput_overrides(config) == {}


class TestSoakSubcommandPlumbing:
    """The subcommand resolves its arguments into one harness run and a run manifest."""

    def _capture_harness_call(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        """Replace `run_harness` with a recorder so the plumbing is testable without a worker."""
        captured: dict[str, Any] = {}

        class _Result:
            num_jobs_completed = 7
            num_jobs_faulted = 0
            elapsed_seconds = 12.0
            exit_reason = "completed"
            succeeded = True

        def _fake_run_harness(config: Any) -> Any:  # noqa: ANN401 - a HarnessConfig recorder
            captured["config"] = config
            return _Result()

        monkeypatch.setattr("horde_worker_regen.harness.run_harness", _fake_run_harness)
        monkeypatch.setattr("horde_worker_regen.benchmark.worker_env.ensure_worker_env", lambda *_a, **_k: None)
        return captured

    def test_overrides_layer_over_the_operator_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """`--override` wins over the carried config, and both land in the manifest and the harness config."""
        captured = self._capture_harness_call(monkeypatch)
        config = tmp_path / "bridgeData.yaml"
        config.write_text("max_threads: 2\nqueue_size: 3\n", encoding="utf-8")
        out_dir = tmp_path / "out"

        rc = main(
            [
                "soak",
                "--mix",
                "lora_storm",
                "--minutes",
                "0.5",
                "--process-mode",
                "fake",
                "--no-loras",
                "--label",
                "arm-b",
                "--bridge-data",
                str(config),
                "--override",
                "queue_size=5",
                "--override",
                "legacy_comfy_vram_unload=true",
                "--out",
                str(out_dir),
            ],
        )
        capsys.readouterr()

        assert rc == 0
        overrides = captured["config"].bridge_data_overrides
        assert overrides == {"max_threads": 2, "queue_size": 5, "legacy_comfy_vram_unload": True}

        manifest = json.loads((out_dir / "soak.json").read_text(encoding="utf-8"))
        assert manifest["label"] == "arm-b"
        assert manifest["mix"] == "lora_storm"
        assert manifest["scenario_id"] == "lora_storm"
        assert manifest["loras_included"] is False
        assert manifest["bridge_overrides"] == overrides
        assert manifest["jobs_completed"] == 7

    def test_soak_seconds_and_timeout_derive_from_minutes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The scenario sustains for `--minutes` and the run timeout adds boot and drain headroom."""
        captured = self._capture_harness_call(monkeypatch)

        rc = main(
            [
                "soak",
                "--minutes",
                "2",
                "--process-mode",
                "fake",
                "--ignore-bridge-data",
                "--out",
                str(tmp_path / "out"),
            ],
        )
        capsys.readouterr()

        assert rc == 0
        config = captured["config"]
        assert config.soak_seconds == 120.0
        assert config.timeout_seconds > 120.0
        assert config.scenario_id == "production_replay"
        assert config.process_mode == "fake"

    def test_ignore_bridge_data_drops_the_operator_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """`--ignore-bridge-data` runs the mix on harness defaults even with a config present."""
        captured = self._capture_harness_call(monkeypatch)
        config = tmp_path / "bridgeData.yaml"
        config.write_text("max_threads: 4\n", encoding="utf-8")

        rc = main(
            [
                "soak",
                "--minutes",
                "0.1",
                "--process-mode",
                "fake",
                "--ignore-bridge-data",
                "--bridge-data",
                str(config),
                "--out",
                str(tmp_path / "out"),
            ],
        )
        capsys.readouterr()

        assert rc == 0
        assert captured["config"].bridge_data_overrides == {}

    def test_whole_card_streak_mix_is_accepted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """`--mix whole_card_streak` runs the sequenced mix with version-id LoRAs from the shared pool."""
        captured = self._capture_harness_call(monkeypatch)
        out_dir = tmp_path / "out"

        rc = main(
            [
                "soak",
                "--mix",
                "whole_card_streak",
                "--minutes",
                "0.5",
                "--process-mode",
                "fake",
                "--ignore-bridge-data",
                "--shared-lora",
                "101",
                "--shared-lora",
                "102",
                "--shared-lora",
                "103",
                "--lora-is-version",
                "--out",
                str(out_dir),
            ],
        )
        capsys.readouterr()

        assert rc == 0
        config = captured["config"]
        assert config.scenario_id == "whole_card_streak"
        assert config.soak_order is SoakDrawOrder.SEQUENCE
        loras = [entry for template in config.soak_image_templates for entry in template.loras]
        assert {entry.name for entry in loras} == {"101", "102", "103"}
        assert all(entry.is_version for entry in loras)
        manifest = json.loads((out_dir / "soak.json").read_text(encoding="utf-8"))
        assert manifest["mix"] == "whole_card_streak"
        assert manifest["lora_is_version"] is True

    @pytest.fixture
    def logged(self) -> Iterator[list[str]]:
        """Collect the messages logged at WARNING and above."""
        messages: list[str] = []
        sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
        yield messages
        # The command replaces the log sinks once it starts a run, so the sink can already be gone.
        with contextlib.suppress(ValueError):
            logger.remove(sink_id)

    def test_scripted_mix_reaches_the_harness_and_the_manifest(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """`--mix scripted` runs the file's jobs in order, and the manifest records the file and the order."""
        captured = self._capture_harness_call(monkeypatch)
        sequence_file = _write_sequence(tmp_path, _SEQUENCE)
        out_dir = tmp_path / "out"

        rc = main(
            [
                "soak",
                "--mix",
                "scripted",
                "--sequence-file",
                str(sequence_file),
                "--process-mode",
                "fake",
                "--ignore-bridge-data",
                "--out",
                str(out_dir),
            ],
        )
        capsys.readouterr()

        assert rc == 0
        config = captured["config"]
        assert config.scenario_id == "scripted"
        assert config.soak_order is SoakDrawOrder.SEQUENCE
        assert [(template.model, template.weight) for template in config.soak_image_templates] == [
            ("Krea2-Turbo_fp8", 3.0),
            ("WAI-NSFW-illustrious-SDXL", 1.0),
            ("Krea2-Turbo_fp8", 2.0),
        ]
        manifest = json.loads((out_dir / "soak.json").read_text(encoding="utf-8"))
        assert manifest["mix"] == "scripted"
        assert manifest["sequence_file"] == str(sequence_file.resolve())
        assert manifest["sequence"] == [
            {"model": "Krea2-Turbo_fp8", "count": 3, "lora_count": 0},
            {"model": "WAI-NSFW-illustrious-SDXL", "count": 1, "lora_count": 2},
            {"model": "Krea2-Turbo_fp8", "count": 2, "lora_count": 1},
        ]

    def test_built_in_mix_manifest_does_not_have_a_sequence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The manifest of a mix that builds its own jobs does not have the sequence fields."""
        self._capture_harness_call(monkeypatch)
        out_dir = tmp_path / "out"

        rc = main(["soak", "--process-mode", "fake", "--ignore-bridge-data", "--out", str(out_dir)])
        capsys.readouterr()

        assert rc == 0
        manifest = json.loads((out_dir / "soak.json").read_text(encoding="utf-8"))
        assert "sequence_file" not in manifest
        assert "sequence" not in manifest

    @pytest.mark.parametrize("pool_flag", ["--shared-lora", "--unique-lora", None])
    def test_scripted_mix_lora_warnings(
        self,
        pool_flag: str | None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        logged: list[str],
    ) -> None:
        """A LoRA pool flag is ignored with a warning, and the synthetic-name warning does not apply."""
        captured = self._capture_harness_call(monkeypatch)
        # The run's log setup would replace the sink that collects the messages.
        monkeypatch.setattr("horde_worker_regen.benchmark.cli._setup_benchmark_file_logging", _make_out_dir)
        monkeypatch.setattr(
            "horde_worker_regen.reference_helper.ensure_model_reference_manager_initialized",
            lambda *_a, **_k: None,
        )

        rc = main(
            [
                "soak",
                "--mix",
                "scripted",
                "--sequence-file",
                str(_write_sequence(tmp_path, _SEQUENCE)),
                "--process-mode",
                "real",
                "--ignore-bridge-data",
                "--out",
                str(tmp_path / "out"),
                *([pool_flag, "999"] if pool_flag is not None else []),
            ],
        )
        capsys.readouterr()

        assert rc == 0
        served = [entry.name for template in captured["config"].soak_image_templates for entry in template.loras]
        assert served == ["101", "102", "103"]
        ignored = [message for message in logged if "--shared-lora and --unique-lora are ignored" in message]
        assert len(ignored) == (1 if pool_flag is not None else 0)
        assert not any("synthetic names" in message for message in logged)

    @pytest.mark.parametrize(
        ("mix", "content", "expected"),
        [
            pytest.param("scripted", None, "needs --sequence-file", id="flag-missing"),
            pytest.param(
                "lora_storm", json.dumps(_SEQUENCE), "lora_storm mix does not read a sequence", id="other-mix"
            ),
            pytest.param("scripted", "[{", "is not valid JSON", id="invalid-json"),
            pytest.param("scripted", "[]", "is an empty array", id="empty-array"),
            pytest.param("scripted", "{}", "must be a JSON array", id="not-an-array"),
            pytest.param(
                "scripted", '[{"model": "A"}, "B"]', "element 2 (counting from 1)", id="element-not-an-object"
            ),
            pytest.param(
                "scripted", '[{"model": "A"}, {"steps": "many"}]', "element 2 (counting", id="invalid-element"
            ),
            pytest.param("scripted", '[{"model": "A", "lora": "101"}]', "unknown fields: lora", id="unknown-field"),
            pytest.param("scripted", '[{"model": "A", "count": 0}]', "count must be at least 1", id="count-below-one"),
        ],
    )
    def test_unusable_sequence_exits_with_a_message(
        self,
        mix: str,
        content: str | None,
        expected: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        logged: list[str],
    ) -> None:
        """Each unusable combination of flags or file content exits with code 2 and does not start a run."""
        captured = self._capture_harness_call(monkeypatch)
        out_dir = tmp_path / "out"
        arguments = ["soak", "--mix", mix, "--process-mode", "fake", "--ignore-bridge-data", "--out", str(out_dir)]
        if content is not None:
            sequence_file = tmp_path / "sequence.json"
            sequence_file.write_text(content, encoding="utf-8")
            arguments += ["--sequence-file", str(sequence_file)]

        rc = main(arguments)

        assert rc == 2
        assert any(expected in message for message in logged), logged
        assert "config" not in captured
        assert not out_dir.exists()

    @pytest.mark.parametrize("is_directory", [False, True])
    def test_unreadable_sequence_file_exits_with_a_message(
        self,
        is_directory: bool,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        logged: list[str],
    ) -> None:
        """A missing path or a directory gives exit code 2 and an error message that includes the path."""
        captured = self._capture_harness_call(monkeypatch)
        path = tmp_path if is_directory else tmp_path / "absent.json"

        rc = main(["soak", "--mix", "scripted", "--process-mode", "fake", "--sequence-file", str(path)])

        assert rc == 2
        assert any(str(path) in message and "could not be read" in message for message in logged), logged
        assert "config" not in captured

    def test_malformed_override_is_rejected_before_any_worker_starts(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A `--override` that is not `key=value` exits non-zero without running the harness."""
        captured = self._capture_harness_call(monkeypatch)

        rc = main(
            [
                "soak",
                "--process-mode",
                "fake",
                "--override",
                "not_a_pair",
                "--out",
                str(tmp_path / "out"),
            ],
        )

        assert rc == 2
        assert "config" not in captured


@pytest.mark.e2e
@pytest.mark.slow
def test_short_fake_soak_runs_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A few seconds of fake-mode soak boots the worker, mints jobs, and writes its manifest.

    Fake mode disables the stats export (its children fabricate durations), so the run reports that it
    cannot be scored offline rather than producing a duty summary; the scoring path itself is covered by
    the session-duty tests. Marked ``slow``: it spawns the real worker process tree, and the soak period
    has to outlast that boot for any job to complete.
    """
    out_dir = tmp_path / "out"

    rc = main(
        [
            "soak",
            "--minutes",
            "0.25",
            "--process-mode",
            "fake",
            "--no-loras",
            "--ignore-bridge-data",
            "--label",
            "smoke",
            "--out",
            str(out_dir),
        ],
    )
    output = capsys.readouterr().out

    assert rc == 0
    assert "Soak finished" in output
    manifest = json.loads((out_dir / "soak.json").read_text(encoding="utf-8"))
    assert manifest["label"] == "smoke"
    assert manifest["process_mode"] == "fake"
    assert manifest["jobs_completed"] >= 1
    assert manifest["jobs_faulted"] == 0
