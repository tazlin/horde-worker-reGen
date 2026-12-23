"""Contains methods for loading the config file."""

import json
import os
import re
from collections.abc import Iterable, Mapping
from enum import auto
from pathlib import Path
from typing import ClassVar

from horde_model_reference.component_hash import ComponentKind, component_kind_for_purpose
from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE, MODEL_REFERENCE_CATEGORY
from horde_model_reference.model_reference_manager import ModelReferenceManager
from horde_model_reference.model_reference_records import ImageGenerationModelRecord
from horde_sdk.ai_horde_api.ai_horde_clients import AIHordeAPIManualClient
from horde_sdk.worker.dispatch.ai_horde.bridge_data import MetaInstruction
from horde_sdk.worker.model_meta import ImageModelLoadResolver
from loguru import logger
from ruamel.yaml import YAML
from strenum import StrEnum

from horde_worker_regen.bridge_data import AIWORKER_ENV_PREFIXES, AIWORKER_REGEN_PREFIX
from horde_worker_regen.bridge_data.beta_source import beta_aware_image_records
from horde_worker_regen.bridge_data.data_model import reGenBridgeData
from horde_worker_regen.bridge_data.disagg_model_selection import (
    is_disagg_optimized_candidate,
    select_disagg_optimized_models,
)
from horde_worker_regen.bridge_data.gpu_config import _split_meta_instructions
from horde_worker_regen.capabilities import DEFAULT_IMAGE_MODELS_TO_LOAD, image_models_unconfigured

DEFAULT_IMAGE_MODELS_MESSAGE = "No models_to_load in bridgeData.yaml; loading the default top 2 models."
"""The line logged when :data:`DEFAULT_IMAGE_MODELS_TO_LOAD` is applied. ``analysis/log_signatures.py`` pins it."""

# The worker-local ``disagg_optimized N`` model-load meta command. The SDK's meta-instruction parser does not
# recognise it, so it survives as a literal name in ``image_models_to_load`` for this module to expand (the
# same worker-local precedent as beta-model expansion). The number is captured on its own.
_DISAGG_OPTIMIZED_REGEX = re.compile(r"^\s*disagg_optimized\s+(\d+)\s*$", re.IGNORECASE)


def _make_image_model_load_resolver(
    horde_model_reference_manager: ModelReferenceManager,
) -> ImageModelLoadResolver:
    """Construct an ``ImageModelLoadResolver`` over the worker's own reference manager.

    Injecting the already-initialised manager makes the SDK read the reference the parent already holds
    instead of building (and network-prefetching) its own. It also bypasses the SDK's internal
    ``asyncio.run()``, so this is safe to call from inside the worker's running reload loop with no
    worker-thread workaround: a config *reload* used to need a throwaway thread only because the SDK
    constructor could not call ``asyncio.run()`` under a running loop, which injection sidesteps.

    Injection requires ``horde_sdk`` new enough to accept the manager; that floor is enforced by the
    dependency pin, not tolerated at runtime, so a skewed install fails loudly rather than silently
    degrading to a network fetch.
    """
    return ImageModelLoadResolver(horde_model_reference_manager)


def _meta_instruction_matches_record(instruction: str, record: ImageGenerationModelRecord) -> bool:
    """Whether a single meta instruction selects ``record`` from the beta (pending-queue) records.

    Mirrors the reference-driven instruction families of ``horde_sdk``'s ``ImageModelLoadResolver`` so
    opted-in beta models are picked up by the same meta instructions the canonical resolver applies.
    The usage-stats families (``TOP N`` / ``BOTTOM N``) are not mirrored: those resolve against the
    horde's stats API, which already returns names for any served model regardless of beta status.
    """

    def matches(pattern: str) -> bool:
        return re.match(pattern, instruction, re.IGNORECASE) is not None

    if matches(MetaInstruction.ALL_REGEX):
        # "all" excludes the heavy baselines unless the operator opted into large models, matching the
        # SDK's remove_large_models so a heavy model is not bulk-loaded without the operator asking.
        if os.getenv("AI_HORDE_MODEL_META_LARGE_MODELS"):
            return True
        return record.baseline not in (
            KNOWN_IMAGE_GENERATION_BASELINE.stable_cascade,
            KNOWN_IMAGE_GENERATION_BASELINE.flux_1,
        )
    if matches(MetaInstruction.ALL_SDXL_REGEX):
        return record.baseline == KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl
    if matches(MetaInstruction.ALL_SD15_REGEX):
        return record.baseline == KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1
    if matches(MetaInstruction.ALL_SD21_REGEX):
        return record.baseline in (
            KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_2_512,
            KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_2_768,
        )
    if matches(MetaInstruction.ALL_INPAINTING_REGEX):
        return bool(record.inpainting)
    if matches(MetaInstruction.ALL_SFW_REGEX):
        return record.nsfw is False
    if matches(MetaInstruction.ALL_NSFW_REGEX):
        return record.nsfw is True
    return False


def _beta_models_for_meta_instructions(
    instructions: Iterable[str],
    beta_records: Mapping[str, ImageGenerationModelRecord],
) -> set[str]:
    """Resolve meta instructions against beta (pending-queue) image records.

    The SDK resolver only sees the canonical reference, so a meta instruction like ``all`` would
    silently exclude every beta model. Apply the same instruction families to the
    beta-merged records so opted-in beta models are selected alongside the canonical ones.
    """
    matched: set[str] = set()
    for instruction in instructions:
        for name, record in beta_records.items():
            if _meta_instruction_matches_record(instruction, record):
                matched.add(name)
    return matched


class UnsupportedConfigFormat(Exception):
    """The config file format is not supported."""

    def __init__(self, file_path: str | Path, file_format: str) -> None:
        """Initialise the exception."""
        super().__init__(f"Unsupported config file format: {file_format} ({file_path})")

    @staticmethod
    def load_from_env_vars(
        *,
        horde_model_reference_manager: ModelReferenceManager,
    ) -> reGenBridgeData:
        """Checks for AIWORKER_REGEN_* format environment variables and loads the config from them."""
        raw_config: dict[str, str] = {}
        for key, value in os.environ.items():
            if key.startswith(AIWORKER_REGEN_PREFIX):
                # Coverts the env var name to the attr name found in the reGenBridgeData model
                raw_config[key[len(AIWORKER_REGEN_PREFIX) :].lower()] = value

        config: dict[str, object] = {}

        for key, value in raw_config.items():
            attr_name = key[len(AIWORKER_REGEN_PREFIX) :].lower()
            if value.lower() in {"true", "false"}:
                config[attr_name] = value.lower() == "true"
            elif any(delimiter in value for delimiter in ["[", ",", ";"]):
                if "[" in value and "]" not in value:
                    raise ValueError(f"Invalid list format for {attr_name}. Missing closing bracket.")
                value_as_list = re.split(r"[\[\],;]", value.strip("[]"))
                config[attr_name] = [item.strip().strip("'").strip('"') for item in value_as_list]
                logger.debug(f"Converted {attr_name} to list: {config[attr_name]} from {value}")
            else:
                config[attr_name] = value

        bridge_data = reGenBridgeData.model_validate(config)

        for set_field in bridge_data.model_fields_set:
            logger.warning(f"AIWORKER_REGEN_{set_field} environment variable set.")

        bridge_data.image_models_to_load = BridgeDataLoader._resolve_meta_instructions(
            bridge_data,
            horde_model_reference_manager,
        )

        return bridge_data

    @staticmethod
    def write_bridge_data_as_dot_env_file(bridge_data: reGenBridgeData, file_path: str | Path) -> None:
        """Write the bridge data to a .env file.

        Args:
            bridge_data (reGenBridgeData): The bridge data to write to the .env file.
            file_path (str | Path): The path to the .env file to write the bridge data to.
        """
        file_path = Path(file_path)

        with open(file_path, "w", encoding="utf-8") as f:
            for field_name, _ in reGenBridgeData.model_fields.items():
                if field_name in bridge_data.model_fields_set:
                    f.write(f"AIWORKER_REGEN_{field_name.upper()}={getattr(bridge_data, field_name)}\n")


class ConfigFormat(StrEnum):
    """The format of the config file."""

    yaml = auto()
    json = auto()


class BridgeDataLoader:
    """Contains methods for loading the config file."""

    _default_image_models_applied: ClassVar[bool] = False
    """Whether the last config this process loaded had the default model list applied.

    Every hot reload goes through :meth:`load`, so :data:`DEFAULT_IMAGE_MODELS_MESSAGE` is edge-triggered on it
    rather than repeated on each save of a config that still lacks the key."""

    @staticmethod
    def _apply_default_image_models(bridge_data: reGenBridgeData) -> None:
        """Mutate an image worker's config that has no ``models_to_load`` to load the default top 2.

        The SDK validator that substitutes ``top 2`` for an empty list does not run on the field's default, so an
        absent key would otherwise load no image model. The meta instruction is split out the way the SDK's
        validation does. A worker without the image role keeps its empty list. The line is logged on the first
        load that applies the default and again only after a load that did not.
        """
        applies = image_models_unconfigured(
            dreamer=bridge_data.dreamer,
            models_to_load_configured=bridge_data.models_to_load_configured,
        )
        if applies:
            bridge_data.image_models_to_load, bridge_data._meta_load_instructions = _split_meta_instructions(
                list(DEFAULT_IMAGE_MODELS_TO_LOAD),
            )
            if not BridgeDataLoader._default_image_models_applied:
                logger.warning(DEFAULT_IMAGE_MODELS_MESSAGE)
        BridgeDataLoader._default_image_models_applied = applies

    @staticmethod
    def _infer_format(file_path: str | Path) -> ConfigFormat:
        """Infer the config file format from the file extension.

        Args:
            file_path (str | Path): The path to the config file.

        Returns:
            ConfigFormat: The config file format.

        Raises:
            UnsupportedConfigFormat: If the config file format is not supported.
        """
        file_path = Path(file_path)

        if file_path.suffix == ".yaml" or file_path.suffix == ".yml":
            return ConfigFormat.yaml

        if file_path.suffix == ".json":
            return ConfigFormat.json

        raise UnsupportedConfigFormat(file_path, file_path.suffix)

    @staticmethod
    def load(
        file_path: str | Path,
        *,
        file_format: ConfigFormat | None = None,
        horde_model_reference_manager: ModelReferenceManager | None = None,
    ) -> reGenBridgeData:
        """Load the config file and validate it.

        Args:
            file_path (str | Path): The path to the config file.
            file_format (ConfigFormat | None, optional): The config file format. Defaults to None. \
            The file format will be inferred from the file extension if not provided.
            horde_model_reference_manager (ModelReferenceManager | None, optional): The model reference manager. \
            Used to resolve meta instructions. Defaults to None.

        Returns:
            reGenBridgeData: The validated config file.

        Raises:
            ValidationError: If the config file is invalid.
            UnsupportedConfigFormat: If the config file format is not supported.

        """
        file_path = Path(file_path)
        # Infer the file format if not provided
        if not file_format:
            file_format = BridgeDataLoader._infer_format(file_path)

        bridge_data: reGenBridgeData | None = None

        if file_format == ConfigFormat.yaml:
            yaml = YAML()
            with open(file_path, encoding="utf-8") as f:
                config = yaml.load(f)

            bridge_data = reGenBridgeData.model_validate(config)
            if bridge_data is not None:
                bridge_data._yaml_loader = yaml

        if file_format == ConfigFormat.json:
            with open(file_path, encoding="utf-8") as f:
                config = json.load(f)

            bridge_data = reGenBridgeData.model_validate(config)

        if not bridge_data:
            raise UnsupportedConfigFormat(file_path, file_format)

        BridgeDataLoader._apply_default_image_models(bridge_data)

        if not horde_model_reference_manager:
            logger.warning(
                "No model reference manager provided. The config file will not be able to resolve meta instructions.",
            )
            return bridge_data

        bridge_data.image_models_to_load = BridgeDataLoader._resolve_meta_instructions(
            bridge_data,
            horde_model_reference_manager,
        )

        reGenBridgeData.load_custom_models()
        BridgeDataLoader._warn_ram_ceiling(bridge_data, horde_model_reference_manager)

        return bridge_data

    @staticmethod
    def load_from_env_vars(
        *,
        horde_model_reference_manager: ModelReferenceManager | None = None,
    ) -> reGenBridgeData:
        """Loads the config from environment variables.

        Both the documented ``AIWORKER_REGEN_<FIELD>`` prefix and the historical ``AIWORKER_<FIELD>`` prefix
        are accepted. Each key is matched against its most specific prefix, and the documented form wins when
        a field is supplied under both.
        """
        raw_env: dict[str, str] = {}
        for prefix in reversed(AIWORKER_ENV_PREFIXES):
            prefix_length = len(prefix)
            for key, value in os.environ.items():
                if not key.startswith(prefix):
                    continue
                if any(len(longer) > prefix_length and key.startswith(longer) for longer in AIWORKER_ENV_PREFIXES):
                    continue
                raw_env[key[prefix_length:].lower()] = value

        config: dict[str, object] = {}
        for attr_name, value in raw_env.items():
            if value.lower() in ("true", "false"):
                config[attr_name] = value.lower() == "true"
            elif any(delimiter in value for delimiter in ["[", ",", ";"]):
                if "[" in value and "]" not in value:
                    raise ValueError(f"Invalid list format for {attr_name}. Missing closing bracket.")
                value_as_list = re.split(r"[\[\],;]", value.strip("[]"))
                config[attr_name] = [item.strip().strip("'").strip('"') for item in value_as_list]
                logger.debug(f"Converted {attr_name} to list: {config[attr_name]} from {value}")
            else:
                config[attr_name] = value

        for field_name, field_info in reGenBridgeData.model_fields.items():
            if field_info.alias is not None and field_name in config:
                config[field_info.alias] = config.pop(field_name)
                logger.warning(
                    f"Config `{field_name}` was set by an environment variable. "
                    f"However, it is an aliased field in the config file. "
                    f"Renaming to `{field_info.alias}`.",
                )

        # Load the config
        bridge_data = reGenBridgeData.model_validate(config)

        for set_field in bridge_data.model_fields_set:
            if bridge_data.model_extra is not None and set_field in bridge_data.model_extra:
                logger.warning(
                    f"Config `{set_field}` was set by an environment variable. "
                    f"However, it is not a valid field in the config file.",
                )
            logger.info(f"Config `{set_field}` was set by an environment variable.")

        BridgeDataLoader._apply_default_image_models(bridge_data)

        if horde_model_reference_manager is not None:
            bridge_data.image_models_to_load = BridgeDataLoader._resolve_meta_instructions(
                bridge_data,
                horde_model_reference_manager,
            )

        if horde_model_reference_manager is not None:
            BridgeDataLoader._warn_ram_ceiling(bridge_data, horde_model_reference_manager)
        bridge_data.load_env_vars()
        bridge_data._loaded_from_env_vars = True
        return bridge_data

    @staticmethod
    def _warn_ram_ceiling(bridge_data: reGenBridgeData, reference_manager: ModelReferenceManager) -> None:
        """Warn once per ceiling/model combination when a healthy offered model exceeds the configured ceiling."""
        from horde_worker_regen.process_management.resources.resource_budget import predict_context_ram_mb

        ceiling = bridge_data.ram_per_process_max_mb
        if ceiling <= 0:
            return
        records = beta_aware_image_records(reference_manager)
        for model in bridge_data.image_models_to_load:
            record = records.get(model)
            seed = predict_context_ram_mb(str(record.baseline), model) if record is not None else None
            if seed is None or seed <= ceiling:
                continue
            key = (ceiling, model)
            if key in BridgeDataLoader._ram_ceiling_warnings:
                continue
            BridgeDataLoader._ram_ceiling_warnings.add(key)
            logger.warning(
                f"ram_per_process_max_mb={ceiling} is below the {seed:.0f} MB context seed for {model!r}; "
                "RAM reclaim uses a model-sized ceiling with slack to avoid recycling a healthy model.",
            )

    _ram_ceiling_warnings: set[tuple[int, str]] = set()

    @staticmethod
    def write_bridge_data_as_dot_env_file(bridge_data: reGenBridgeData, file_path: str | Path) -> None:
        """Write the bridge data to a .env file.

        Args:
            bridge_data (reGenBridgeData): The bridge data to write to the .env file.
            file_path (str | Path): The path to the .env file to write the bridge data to.
        """
        file_path = Path(file_path)

        with open(file_path, "w", encoding="utf-8") as f:
            for field_name, _ in reGenBridgeData.model_fields.items():
                if field_name in bridge_data.model_fields_set:
                    field_info = reGenBridgeData.model_fields[field_name]
                    config_field_value = getattr(bridge_data, field_name)
                    if config_field_value == field_info.default:
                        continue

                    field_alias = field_info.alias

                    f.write(
                        f"{AIWORKER_REGEN_PREFIX}{field_name.upper() if field_alias is None else field_alias.upper()}"
                        f"={config_field_value}\n",
                    )

    @staticmethod
    def _resolve_meta_instructions(  # FIXME: This should be moved into the SDK
        bridge_data: reGenBridgeData,
        horde_model_reference_manager: ModelReferenceManager,
        *,
        bounded_beta_read: bool = False,
    ) -> list[str]:
        """Resolve the meta instructions in the bridge data. Note that this modifies the bridge data in place.

        Args:
            bridge_data (reGenBridgeData): The bridge data.
            horde_model_reference_manager (ModelReferenceManager): The model reference manager.
            bounded_beta_read (bool): Read the pending (beta) queue with the bounded provider. Short-lived
                benchmark processes pass this.

        Returns:
            list[str]: The image models that will be loaded.
        """
        load_resolver = _make_image_model_load_resolver(horde_model_reference_manager)

        # Reconcile the SDK's env-var transport to the config here, the one chokepoint every resolution path
        # flows through (startup, env-var config, and config reload). The SDK's remove_large_models gates the
        # `all` instruction on AI_HORDE_MODEL_META_LARGE_MODELS being unset regardless of the param below, and
        # that env var is never otherwise cleared, so a reload from large-models-on to off (e.g. via the TUI)
        # would keep the stale value and keep loading Flux/Stable Cascade. Make the config authoritative every
        # time models are resolved.
        if bridge_data.load_large_models:
            os.environ["AI_HORDE_MODEL_META_LARGE_MODELS"] = "1"
        elif os.environ.pop("AI_HORDE_MODEL_META_LARGE_MODELS", None) is not None:
            logger.warning(
                "AI_HORDE_MODEL_META_LARGE_MODELS was set but `load_large_models` is false; clearing it so "
                "large models (e.g. Flux, Stable Cascade) are not loaded.",
            )

        # The SDK resolver only reads the canonical reference, which never includes a PRIMARY's pending-queue
        # (beta) models. The merged view keeps opted-in beta models through the meta-instruction expansion
        # below, the known-models filter and the on-disk filter.
        beta_records = beta_aware_image_records(horde_model_reference_manager, bounded=bounded_beta_read)

        # Expand the worker-local `disagg_optimized N` command before the SDK families below: it strips its
        # own literal from image_models_to_load and appends the resolved concrete names, which then flow
        # through the known-models filter and skip/on-disk passes exactly like any other listed model.
        BridgeDataLoader._resolve_disagg_optimized_instructions(bridge_data, beta_records)

        # Pass the config flag through so the resolver strips large baselines (Flux, Stable Cascade) for the
        # stats-based families (`top N`/`bottom N`) too, not only the `all` instruction. Without this the SDK
        # param defaults to True and those families could surface a large model even with the flag off.
        # horde_sdk's ImageModelLoadResolver indexes ``all_model_references[image_generation]`` without
        # guarding a missing key (it guards a None *value*, not an absent *category*). When the image
        # generation reference is unavailable, every model meta-instruction (``top N``, ``all <baseline>``,
        # inpainting, ...) raises KeyError and crashes worker startup here. Detect that and skip the SDK
        # expansion: with no image reference there is nothing to expand to, and an alchemist-only/CPU worker
        # reaches this legitimately. Beta-model expansion is independent of the SDK and still runs.
        image_generation_available = bool(
            horde_model_reference_manager.get_all_model_references().get(MODEL_REFERENCE_CATEGORY.image_generation),
        )
        if not image_generation_available and (
            bridge_data.meta_load_instructions or bridge_data.meta_skip_instructions
        ):
            logger.warning(
                "The image generation model reference is unavailable, so model meta-instructions "
                f"(load={bridge_data.meta_load_instructions}, skip={bridge_data.meta_skip_instructions}) cannot "
                "be expanded; no image models will be resolved from them. This is expected on an "
                "alchemist-only/CPU worker; otherwise check that the image model reference downloaded.",
            )

        resolved_models = None
        if bridge_data.meta_load_instructions is not None:
            resolved_models = (
                load_resolver.resolve_meta_instructions(
                    list(bridge_data.meta_load_instructions),
                    AIHordeAPIManualClient(),
                    load_large_models=bridge_data.load_large_models,
                )
                if image_generation_available
                else set()
            )
            resolved_models |= _beta_models_for_meta_instructions(bridge_data.meta_load_instructions, beta_records)

        if bridge_data.meta_skip_instructions is not None:
            skip_models: set[str] = (
                load_resolver.resolve_meta_instructions(
                    list(bridge_data.meta_skip_instructions),
                    AIHordeAPIManualClient(),
                    load_large_models=bridge_data.load_large_models,
                )
                if image_generation_available
                else set()
            )
            skip_models |= _beta_models_for_meta_instructions(bridge_data.meta_skip_instructions, beta_records)
            existing_skip_models = set(bridge_data.image_models_to_skip)
            bridge_data.image_models_to_skip = list(existing_skip_models.union(skip_models))

        if resolved_models is not None:
            bridge_data.image_models_to_load = list(set(bridge_data.image_models_to_load + list(resolved_models)))

        if bridge_data.image_models_to_skip is not None and len(bridge_data.image_models_to_skip) > 0:
            bridge_data.image_models_to_load = list(
                set(bridge_data.image_models_to_load) - set(bridge_data.image_models_to_skip),
            )

        # Preserve configured custom names through the reference filter. Startup readiness validation later
        # removes any custom entry whose file/registry is unusable before a child can spawn or a pop can occur.
        # Keeping them here also makes the TUI's "add to Offer list" choice authoritative instead of having the
        # popper advertise every custom definition unconditionally.
        custom_model_names = {definition.name for definition in bridge_data.custom_models}
        known_models = set(beta_records).union(custom_model_names)

        total_resolved_models = len(bridge_data.image_models_to_load)
        unknown_models = sorted(set(bridge_data.image_models_to_load) - known_models)

        bridge_data.image_models_to_load = list(set(bridge_data.image_models_to_load) & known_models)

        if unknown_models:
            logger.info(
                f"Resolved {total_resolved_models} models, but only {len(bridge_data.image_models_to_load)} "
                f"are known to the model reference. Dropped {len(unknown_models)} unknown model(s): "
                f"{unknown_models}",
            )

        # Resolve the shared reference and disk policy once, without editing raw card lists or adding
        # their models to the global default inherited by other cards. The runtime plan applies skips,
        # registry readiness and drive selection separately.
        override_names: set[str] = set()
        for override in bridge_data.gpu_overrides.values():
            literals, _ = _split_meta_instructions(override.image_models_to_load or [])
            override_names.update(literals)
        unknown_overrides = override_names - known_models
        if unknown_overrides:
            logger.info(f"Dropped unknown models from GPU overrides: {sorted(unknown_overrides)}")

        allowed = known_models
        if bridge_data.only_models_on_disk:
            requested = set(bridge_data.image_models_to_load) | (override_names & known_models)
            # Custom names are checked by the startup registry, outside the public disk scan.
            present = BridgeDataLoader._filter_to_models_on_disk(
                sorted(requested - custom_model_names),
                horde_model_reference_manager,
            )
            allowed = set(present) | custom_model_names
            bridge_data.image_models_to_load = [name for name in bridge_data.image_models_to_load if name in allowed]
        bridge_data._excluded_override_models = frozenset(override_names - allowed)

        return bridge_data.image_models_to_load

    @staticmethod
    def _image_popularity_order() -> list[str]:
        """Return image-model names ordered most-popular first, from the same source ``top N`` uses.

        Fetches the horde image-stats usage counts (monthly timeframe) and orders every named model by
        descending usage, reusing the SDK's own ranking so ``disagg_optimized`` and ``top N`` share one
        popularity signal. Best-effort: a network or API error yields an empty order, and the caller then
        ranks by cluster size and name alone.
        """
        from horde_sdk.ai_horde_api.apimodels import (
            ImageStatsModelsRequest,
            ImageStatsModelsResponse,
            StatsModelsTimeframe,
        )
        from horde_sdk.ai_horde_api.consts import MODEL_STATE
        from horde_sdk.generic_api.apimodels import RequestErrorResponse

        try:
            response = AIHordeAPIManualClient().submit_request(
                ImageStatsModelsRequest(model_state=MODEL_STATE.known),
                ImageStatsModelsResponse,
            )
        except Exception as e:  # noqa: BLE001 - popularity is best-effort; any failure degrades to no order.
            logger.warning(
                f"`disagg_optimized`: could not fetch model usage stats for popularity ranking: "
                f"{type(e).__name__}: {e}",
            )
            return []

        if isinstance(response, RequestErrorResponse):
            logger.warning(f"`disagg_optimized`: model usage stats request failed: {response.message}")
            return []

        timeframe_models = response.get_timeframe(StatsModelsTimeframe.month)
        return ImageModelLoadResolver.resolve_top_n_model_names(
            len(timeframe_models),
            response,
            StatsModelsTimeframe.month,
        )

    @staticmethod
    def _local_disagg_component_hashes(
        candidate_names: Iterable[str],
        reference_records: Mapping[str, ImageGenerationModelRecord],
    ) -> dict[str, dict[ComponentKind, str]]:
        """Read on-disk component-identity sidecars for the candidates, keyed by model then component kind.

        Only checkpoints already present on disk contribute (a sidecar is written beside the checkpoint), so
        this is independent of record hash coverage: a model with no sidecar simply falls back to its record
        hashes. Best-effort throughout, so a stat/read failure on one model never blocks the others.
        """
        from horde_model_reference import resolve_weights_root
        from horde_model_reference.component_identity import read_sidecar

        from horde_worker_regen.model_download_plan import extra_model_roots_from_env, primary_checkpoint_path_for

        weights_root = resolve_weights_root()
        extra_roots = extra_model_roots_from_env()

        local_hashes: dict[str, dict[ComponentKind, str]] = {}
        for name in candidate_names:
            record = reference_records.get(name)
            if record is None:
                continue
            try:
                checkpoint_path = primary_checkpoint_path_for(record, weights_root, extra_roots=extra_roots)
                if checkpoint_path is None or not checkpoint_path.exists():
                    continue
                sidecar = read_sidecar(checkpoint_path)
            except Exception as e:  # noqa: BLE001 - a single model's sidecar failure must not block the rest.
                logger.debug(f"`disagg_optimized`: sidecar lookup for {name!r} failed: {type(e).__name__}: {e}")
                continue
            if sidecar is None:
                continue
            kinds: dict[ComponentKind, str] = {}
            for kind_value, component in sidecar.embedded.items():
                kind = component_kind_for_purpose(kind_value)
                if kind is not None:
                    kinds[kind] = component.content_hash
            if kinds:
                local_hashes[name] = kinds
        return local_hashes

    @staticmethod
    def _resolve_disagg_optimized_instructions(
        bridge_data: reGenBridgeData,
        reference_records: Mapping[str, ImageGenerationModelRecord],
    ) -> None:
        """Expand any ``disagg_optimized N`` entries in ``image_models_to_load`` in place.

        Strips the literal command(s) from the list and appends the resolved concrete model names. Selection
        ranks the disaggregation-eligible, downloadable models by shared-VAE cluster size then popularity (see
        :func:`select_disagg_optimized_models`). The chosen set and its cluster rationale are logged once at
        INFO; a hash-data-free fall back to pure popularity order is logged as such. When more than one
        command is present the largest ``N`` wins.
        """
        requested_counts: list[int] = []
        remaining: list[str] = []
        for entry in bridge_data.image_models_to_load:
            match = _DISAGG_OPTIMIZED_REGEX.match(entry) if isinstance(entry, str) else None
            if match is not None:
                requested_counts.append(int(match.group(1)))
            else:
                remaining.append(entry)

        if not requested_counts:
            return

        bridge_data.image_models_to_load = remaining
        n = max(requested_counts)
        if len(requested_counts) > 1:
            logger.warning(
                f"Multiple `disagg_optimized` instructions found ({requested_counts}); using the largest N={n}.",
            )

        if not reference_records:
            logger.warning(
                "`disagg_optimized` was requested but the image model reference is unavailable; no models "
                "were resolved from it.",
            )
            return

        candidate_names = [name for name, record in reference_records.items() if is_disagg_optimized_candidate(record)]
        if not candidate_names:
            logger.warning(
                "`disagg_optimized` found no disaggregation-eligible, downloadable models in the reference.",
            )
            return

        popularity_order = BridgeDataLoader._image_popularity_order()
        local_hashes = BridgeDataLoader._local_disagg_component_hashes(candidate_names, reference_records)

        selection = select_disagg_optimized_models(
            reference_records,
            n,
            popularity_order=popularity_order,
            local_component_hashes=local_hashes,
        )

        if not selection.hash_data_available:
            logger.info(
                "`disagg_optimized` found no VAE component-hash data (neither record nor local sidecar); "
                "ranking by popularity alone.",
            )
        logger.info(
            f"`disagg_optimized {n}` selected {len(selection.selected)} of {selection.candidate_count} "
            f"eligible model(s): {selection.selected}. Shared-VAE cluster sizes: {selection.cluster_sizes}.",
        )

        existing = set(bridge_data.image_models_to_load)
        bridge_data.image_models_to_load = bridge_data.image_models_to_load + [
            name for name in selection.selected if name not in existing
        ]

    @staticmethod
    def _filter_to_models_on_disk(
        model_names: list[str],
        horde_model_reference_manager: ModelReferenceManager,
    ) -> list[str]:
        """Drop any resolved model whose files are not already present on disk (no download is queued).

        Honors ``only_models_on_disk``. Presence is an existence-only check against the same weights
        roots the download planner uses, so the served set is pinned to what the operator already has. The
        records come from the merged canonical-plus-beta view, since a beta model's files are found through
        its pending-queue record.
        """
        from horde_worker_regen.model_download_plan import is_model_present

        image_records = beta_aware_image_records(horde_model_reference_manager)

        on_disk = [name for name in model_names if is_model_present(name, image_records)]

        dropped = sorted(set(model_names).difference(on_disk))
        if dropped:
            logger.info(
                f"only_models_on_disk is set. Dropped {len(dropped)} model(s) not present on disk and kept "
                f"{len(on_disk)} already-downloaded model(s). Dropped: {dropped}",
            )

        return on_disk
