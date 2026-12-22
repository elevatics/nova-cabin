"""Check the installed Edge-LLM cache offline, without constructing an engine."""
import os
import sys
from pathlib import Path


def main(config: Path) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from tensorrt_edgellm.server.runtime import engine_build as build

    from cabin.config import Settings
    from cabin.trt_broker.engines import llm_kwargs, specs_from_settings

    cfg = Settings.load(config)
    cache = cfg.trt_cache_dir()
    specs = specs_from_settings(cfg)
    failed = not specs
    for spec in specs:
        try:
            args = llm_kwargs(spec, cache)
            method = args.get("speculative_config", {}).get("method", "none")
            if method not in ("none", "mtp"):
                raise ValueError("unsupported cache validation mode")
            opts = build.BuildOptions(max_input_len=args["max_input_len"],
                                      max_batch_size=args["max_batch_size"],
                                      max_kv_cache_capacity=args["max_kv_cache_capacity"],
                                      spec_type=method)
            model = build.resolve_model_dir(spec.model, cache)
            bundle = build.bundle_cache_path(model, cache, opts)
            ready = build._is_ready(model, bundle, opts)
            print(spec.role, "cache matched" if ready else "missing or incompatible cache")
            failed |= not ready
        except Exception as exc:
            print(spec.role, "offline cache check failed", type(exc).__name__)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
