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


_OVERHEAD = 512


def _max_doc_tokens() -> int:
    return config.MAX_MODEL_LEN - _OVERHEAD - config.MAX_ANSWER_TOKENS


def build_judge_prompt(tok, document: str) -> str:
    max_doc_tok = _max_doc_tokens()
    ids = tok.encode(document, add_special_tokens=False)
    truncated = len(ids) > max_doc_tok
    if truncated:
        document = tok.decode(ids[:max_doc_tok], skip_special_tokens=True)

    messages = [
        {"role": "system", "content": prompts.JUDGE_SYSTEM},
        {"role": "user", "content": prompts.JUDGE_USER.format(document=document)},
    ]
    prompt = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,  # thinking OFF
    )
    prompt += "<think></think>\n"  # hard-close think block
    return prompt, truncated


VALID = {"low", "medium", "high"}


@dataclass
class JudgeResult:
    clarity: str = "unknown"
    clarity_reason: str = ""
    coherence: str = "unknown"
    coherence_reason: str = ""
    grammar: str = "unknown"
    grammar_reason: str = ""
    depth: str = "unknown"
    depth_reason: str = ""
    usefulness: str = "unknown"
    usefulness_reason: str = ""
    overall: str = "unknown"
    main_topic: str = "unknown"
    doc_type: str = "unknown"
    truncated: bool = False
    answer: str = ""


def _parse(text: str) -> dict:
    rating_pats = {
        "clarity": r"^Clarity\s*:\s*(\w+)",
        "coherence": r"^Coherence\s*:\s*(\w+)",
        "grammar": r"^Grammar\s*:\s*(\w+)",
        "depth": r"^Depth\s*:\s*(\w+)",
        "usefulness": r"^Usefulness\s*:\s*(\w+)",
        "overall": r"^Overall\s*:\s*(\w+)",
        "main_topic": r"^Main topic\s*:\s*(.+)",
        "doc_type": r"^Document type\s*:\s*(.+)",
    }
    reason_pats = {
        f"{k}_reason": rf"^(?:{k.capitalize()}[^\n]*\n)?Explanation\s*:\s*(.+)"
        for k in ["clarity", "coherence", "grammar", "depth", "usefulness"]
    }

    out = {}
    for key, pat in {**rating_pats, **reason_pats}.items():
        m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if m:
            val = m.group(1).strip()
            if key not in ("main_topic", "doc_type") and not key.endswith("_reason"):
                val = val.lower()
                val = val if val in VALID else "unknown"
            out[key] = val
    return out


def parse_output(raw: str, truncated: bool = False) -> JudgeResult:
    # strip any leaked think block just in case
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    parsed = _parse(text)
    return JudgeResult(
        answer=text,
        truncated=truncated,
        **{
            k: parsed.get(k, "" if k.endswith("_reason") else "unknown")
            for k in [
                "clarity",
                "clarity_reason",
                "coherence",
                "coherence_reason",
                "grammar",
                "grammar_reason",
                "depth",
                "depth_reason",
                "usefulness",
                "usefulness_reason",
                "overall",
                "main_topic",
                "doc_type",
            ]
        },
    )


_SAMPLING = None


def get_sampling_params():
    global _SAMPLING
    if _SAMPLING is None:
        _SAMPLING = SamplingParams(
            n=1,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            max_tokens=config.MAX_ANSWER_TOKENS,  # no THINKING_BUDGET needed
        )
    return _SAMPLING


def judge_batch(tok, llm, documents: list[str]) -> list[JudgeResult]:
    prompts_built = []
    truncation_flags = []

    for doc in documents:
        prompt, truncated = build_judge_prompt(tok, doc)
        prompts_built.append(prompt)
        truncation_flags.append(truncated)

    outputs = llm.generate(prompts_built, get_sampling_params())
    return [
        parse_output(out.outputs[0].text, trunc)
        for out, trunc in zip(outputs, truncation_flags)
    ]
