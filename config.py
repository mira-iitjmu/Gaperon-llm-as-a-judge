import torch

MODEL_ID = (
    "/root/persistent/checkpoints/ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4"
)
QUANTIZATION = "awq_marlin"
GPU_MEMORY_UTILIZATION = 0.90
MAX_MODEL_LEN = 4096
MAX_ANSWER_TOKENS = 1024
MAX_DOC_TOKENS = 1024
TEMPERATURE = 0.7
TOP_P = 0.9
BATCH_SIZE = 1000  # prompts per llm.generate() call
SAVE_EVERY = 100  # write results to disk every N samples


NUM_GPUS = torch.cuda.device_count()


def get_parallelism_kwargs() -> dict:
    if NUM_GPUS <= 1:
        return dict(tensor_parallel_size=1)
    elif NUM_GPUS == 8:
        return dict(tensor_parallel_size=1, data_parallel_size=8)
    else:
        return dict(tensor_parallel_size=NUM_GPUS)
