from __future__ import annotations


def disable_transformers_sklearn_optional() -> None:
    """Avoid optional sklearn/scipy imports inside transformers generation code.

    The Qwen LoRA/DPO scripts do not need sklearn. In the ann conda environment,
    sklearn/scipy can pull binary extensions that require a newer system
    libstdc++ than the WSL runtime exposes, while CUDA works correctly without
    altering LD_LIBRARY_PATH. Marking sklearn as unavailable keeps transformers
    on the code path we actually need.
    """
    try:
        import transformers.utils.import_utils as import_utils
    except Exception:
        return
    import_utils._sklearn_available = False

