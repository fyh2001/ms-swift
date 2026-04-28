from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_PATCH_FLAG = "_patched_gemma4_fa_attention"

def _fa_supports_head_dim_512() -> bool:
    """
    Check if the flash attention library supports head dimension 512.
    """
    try:
        import flash_attn
        from packaging.version import Version
    except Exception:
        return False

    fa_512_min_version = os.environ.get("FA_HEAD_DIM_512_MIN_VERSION", "99.99.99")
    try:
        return Version(flash_attn.__version__) >= Version(fa_512_min_version)
    except Exception:
        return False

def apply(force: bool = False) -> bool:
    try:
        import transformers
        from transformers.models.gemma4 import modeling_gemma4
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
            Gemma4TextAttention,
        )

    except Exception as e:
        logger.warning(f"[gemma4_fa_patch] transformers/Gemma4 not importable, skip: {e}")
        return False

    if getattr(Gemma4TextAttention, _PATCH_FLAG, False):
        return True

    if not force and _fa_supports_head_dim_512():
        logger.info("[gemma4_fa_patch] flash_attn already supports head_dim=512, skip patch")
        return False

    Gemma4ForConditionalGeneration._support_flash_attn = True

    _origin_forward = Gemma4TextAttention.forward

    def _patched_forward(self, *args, **kwargs):
        _impl = getattr(self.config, "_attn_implementation", None)
        if (
            _impl in ("flash_attention_2", "flash_attention_3") and
            getattr(self, "layer_type", None) == "full_attention"
        ):
            self.config._attn_implementation = "sdpa"
            try:
                return _origin_forward(self, *args, **kwargs)
            finally:
                self.config._attn_implementation = _impl
        return _origin_forward(self, *args, **kwargs)

    Gemma4TextAttention.forward = _patched_forward
    setattr(Gemma4TextAttention, _PATCH_FLAG, True)

    logger.info(
        f"[gemma4_fa_patch] applied (transformers={transformers.__version__}); "
        f"full_attention layers will fall back to SDPA when FA2/FA3 is requested"
    )
    return True


if os.environ.get("GEMMA4_FA_PATCH_AUTO", "0") == "1":
    apply()
