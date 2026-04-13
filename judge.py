from ast import Import
import re
import json
from dataclasses import dataclass, asdict
from enum import Enum
from pydantic import BaseModel, ValidationError
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from transformers import AutoTokenizer
import config
import prompts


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


def _max_doc_tokens() -> int:
    return config.MAX_DOC_TOKENS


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


# ---------------------------------------------------------------------------
# Pydantic schema for guided decoding
# ---------------------------------------------------------------------------


class Rating(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class JudgeSchema(BaseModel):
    explanation: str
    clarity: Rating
    coherence: Rating
    grammar: Rating
    depth: Rating
    usefulness: Rating
    overall: Rating


# ---------------------------------------------------------------------------
# Dataclass for downstream use (unchanged interface)
# ---------------------------------------------------------------------------


@dataclass
class JudgeResult:
    explanation: str = ""
    clarity: str = "unknown"
    coherence: str = "unknown"
    grammar: str = "unknown"
    depth: str = "unknown"
    usefulness: str = "unknown"
    overall: str = "unknown"
    truncated: bool = False
    answer: str = ""


def parse_output(raw: str, truncated: bool = False) -> JudgeResult:
    # Strip any think blocks the model may have emitted before the JSON
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    # Extract the first JSON object in the output (guided decoding should
    # produce clean JSON, but this handles any stray prefix/suffix tokens)
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if not json_match:
        return JudgeResult(answer=text, truncated=truncated)

    try:
        parsed = JudgeSchema.model_validate_json(json_match.group())
        return JudgeResult(
            answer=text,
            truncated=truncated,
            explanation=parsed.explanation,
            clarity=parsed.clarity.value,
            coherence=parsed.coherence.value,
            grammar=parsed.grammar.value,
            depth=parsed.depth.value,
            usefulness=parsed.usefulness.value,
            overall=parsed.overall.value,
        )
    except (ValidationError, json.JSONDecodeError):
        # Graceful fallback — return whatever we have with answer for debugging
        return JudgeResult(answer=text, truncated=truncated)


_SAMPLING = None


def get_sampling_params():
    global _SAMPLING
    if _SAMPLING is None:
        _SAMPLING = SamplingParams(
            n=1,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            max_tokens=config.MAX_ANSWER_TOKENS,
            structured_outputs=StructuredOutputsParams(  # <-- was guided_decoding=GuidedDecodingParams(...)
                json=JudgeSchema.model_json_schema(),
            ),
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
