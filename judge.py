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


def build_judge_prompt(tok, document: str) -> tuple[str, bool]:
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
        enable_thinking=False,
    )
    prompt += "<think></think>\n"
    return prompt, truncated


VALID = {"low", "medium", "high"}


@dataclass
class JudgeResult:
    explanation: str = ""
    clarity: str = "unknown"
    coherence: str = "unknown"
    grammar: str = "unknown"
    depth: str = "unknown"
    usefulness: str = "unknown"
    overall: str = "unknown"
    main_topic: str = "unknown"
    truncated: bool = False
    answer: str = ""


def _parse(text: str) -> dict:
    out = {}

    # single explanation line
    m = re.search(r"^Explanation\s*:\s*(.+)", text, re.IGNORECASE | re.MULTILINE)
    out["explanation"] = m.group(1).strip() if m else ""

    # ratings
    for key in ["clarity", "coherence", "grammar", "depth", "usefulness", "overall"]:
        m = re.search(rf"^{key}\s*:\s*(\w+)", text, re.IGNORECASE | re.MULTILINE)
        if m:
            val = m.group(1).strip().lower()
            out[key] = val if val in VALID else "unknown"

    # main topic
    m = re.search(r"^Main topic\s*:\s*(.+)", text, re.IGNORECASE | re.MULTILINE)
    out["main_topic"] = m.group(1).strip() if m else "unknown"

    return out


def parse_output(raw: str, truncated: bool = False) -> JudgeResult:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    parsed = _parse(text)
    return JudgeResult(
        answer=text,
        truncated=truncated,
        **{
            k: parsed.get(k, "unknown" if k != "explanation" else "")
            for k in [
                "explanation",
                "clarity",
                "coherence",
                "grammar",
                "depth",
                "usefulness",
                "overall",
                "main_topic",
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
            max_tokens=config.MAX_ANSWER_TOKENS,
        )
    return _SAMPLING


def judge_batch(tok, llm, documents: list[str]) -> list[JudgeResult]:
    prompts_built, truncation_flags = [], []
    for doc in documents:
        prompt, truncated = build_judge_prompt(tok, doc)
        prompts_built.append(prompt)
        truncation_flags.append(truncated)

    outputs = llm.generate(prompts_built, get_sampling_params())
    return [
        parse_output(out.outputs[0].text, trunc)
        for out, trunc in zip(outputs, truncation_flags)
    ]
