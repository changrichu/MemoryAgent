"""LoRA 微调(实验性,懒加载,需 finetune extra)"""


def __getattr__(name):
    if name in ("LoRAFineTuner", "TrainingDataCollector", "FineTuneHook"):
        from . import lora_hook

        return getattr(lora_hook, name)
    raise AttributeError(name)


__all__ = ["LoRAFineTuner", "TrainingDataCollector"]
