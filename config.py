import torch

MODEL_ID = "/root/persistent/checkpoints/RedHatAI/sarvam-30b-FP8-dynamic"
GPU_MEMORY_UTILIZATION = 0.85
MAX_MODEL_LEN = 4096
MAX_ANSWER_TOKENS = 1024
MAX_DOC_TOKENS = 1024
TEMPERATURE = 0.1
TOP_P = 0.9
BATCH_SIZE = 1000  # prompts per llm.generate() call
SAVE_EVERY = 100  # write results to disk every N samples


NUM_GPUS = torch.cuda.device_count()


def get_parallelism_kwargs() -> dict:
    if NUM_GPUS <= 1:
        return dict(tensor_parallel_size=1)
    elif NUM_GPUS == 2:
        return dict(tensor_parallel_size=2, enable_expert_parallel=True)
    elif NUM_GPUS == 4:
        return dict(tensor_parallel_size=4, enable_expert_parallel=True)
    elif NUM_GPUS == 8:
        return dict(
            tensor_parallel_size=1, data_parallel_size=8, enable_expert_parallel=True
        )
    else:
        return dict(tensor_parallel_size=NUM_GPUS, enable_expert_parallel=True)
