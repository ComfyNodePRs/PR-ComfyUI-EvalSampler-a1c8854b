from .eval_sampler import EvalSampler

NODE_CLASS_MAPPINGS = {
    "EvalSampler": EvalSampler
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EvalSampler": "Eval Sampler (Advanced)"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
