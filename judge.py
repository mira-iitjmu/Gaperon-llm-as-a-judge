# judge.py

import re
from dataclasses import dataclass, asdict
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import config, prompts


def load_model():
    tok = AutoTokenizer.from_pretrained(config.MODEL_ID, trust_remote_code=True)
    llm = LLM(
        model=config.MODEL_ID,
        dtype="auto",
        trust_remote_code=True,
        gpu_memory_utilization=config.GPU_MEMORY_UTILIZATION,
        max_model_len=config.MAX_MODEL_LEN,
        **config.get_parallelism_kwargs(),
    )
    return tok, llm


# ── Prompt builder with length guard ─────────────────────────────────────────

# tokens reserved for system prompt + user template overhead + output
_OVERHEAD = 512  # conservative estimate for system+template tokens


def _max_doc_tokens() -> int:
    return (
        config.MAX_MODEL_LEN
        - _OVERHEAD
        - config.THINKING_BUDGET
        - config.MAX_ANSWER_TOKENS
    )


def build_judge_prompt(tok, document: str) -> str:
    # Truncate document if it would overflow the context
    max_doc_tok = _max_doc_tokens()
    token_ids = tok.encode(document, add_special_tokens=False)
    if len(token_ids) > max_doc_tok:
        token_ids = token_ids[:max_doc_tok]
        document = tok.decode(token_ids, skip_special_tokens=True)

    messages = [
        {"role": "system", "content": prompts.JUDGE_SYSTEM},
        {"role": "user", "content": prompts.JUDGE_USER.format(document=document)},
    ]
    return tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=True,
    )


# ── Output parsing ────────────────────────────────────────────────────────────

VALID = {"low", "medium", "high"}


@dataclass
class JudgeResult:
    clarity: str = "unknown"
    coherence: str = "unknown"
    grammar: str = "unknown"
    depth: str = "unknown"
    usefulness: str = "unknown"
    overall: str = "unknown"
    main_topic: str = "unknown"
    doc_type: str = "unknown"
    thinking: str = ""
    answer: str = ""
    truncated: bool = False  # flag so you know which rows were cut


def _split_think(raw: str) -> tuple[str, str]:
    m = re.match(r"<think>(.*?)</think>\s*(.*)", raw, re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m2 = re.match(r"<think>(.*)", raw, re.DOTALL)
    return (m2.group(1).strip() if m2 else raw.strip()), ""


def _parse(answer: str) -> dict:
    patterns = {
        "clarity": r"^Clarity\s*:\s*(\w+)",
        "coherence": r"^Coherence\s*:\s*(\w+)",
        "grammar": r"^Grammar\s*:\s*(\w+)",
        "depth": r"^Depth\s*:\s*(\w+)",
        "usefulness": r"^Usefulness\s*:\s*(\w+)",
        "overall": r"^Overall\s*:\s*(\w+)",
        "main_topic": r"^Main topic\s*:\s*(.+)",
        "doc_type": r"^Document type\s*:\s*(.+)",
    }
    out = {}
    for key, pat in patterns.items():
        m = re.search(pat, answer, re.IGNORECASE | re.MULTILINE)
        if m:
            val = m.group(1).strip().lower()
            out[key] = (
                val
                if (key in ("main_topic", "doc_type") or val in VALID)
                else "unknown"
            )
    return out


def parse_output(raw: str, truncated: bool = False) -> JudgeResult:
    thinking, answer = _split_think(raw)
    parsed = _parse(answer)
    return JudgeResult(
        thinking=thinking,
        answer=answer,
        truncated=truncated,
        **{
            k: parsed.get(k, "unknown")
            for k in [
                "clarity",
                "coherence",
                "grammar",
                "depth",
                "usefulness",
                "overall",
                "main_topic",
                "doc_type",
            ]
        },
    )


# ── Batched judge ─────────────────────────────────────────────────────────────

_SAMPLING = None


def get_sampling_params():
    global _SAMPLING
    if _SAMPLING is None:
        _SAMPLING = SamplingParams(
            n=1,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            max_tokens=config.THINKING_BUDGET + config.MAX_ANSWER_TOKENS,
        )
    return _SAMPLING


def judge_batch(tok, llm, documents: list[str]) -> list[JudgeResult]:
    max_doc_tok = _max_doc_tokens()
    truncated = []
    prompts_built = []

    for doc in documents:
        ids = tok.encode(doc, add_special_tokens=False)
        was_truncated = len(ids) > max_doc_tok
        truncated.append(was_truncated)
        if was_truncated:
            doc = tok.decode(ids[:max_doc_tok], skip_special_tokens=True)
        prompts_built.append(build_judge_prompt(tok, doc))

    outputs = llm.generate(prompts_built, get_sampling_params())
    return [
        parse_output(out.outputs[0].text, trunc)
        for out, trunc in zip(outputs, truncated)
    ]
