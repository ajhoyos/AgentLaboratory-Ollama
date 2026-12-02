import time, tiktoken
from openai import OpenAI  # client for Ollama's OpenAI-compatible endpoint
import os, re, json, threading

TOKENS_IN = dict()
TOKENS_OUT = dict()

encoding = tiktoken.get_encoding("cl100k_base")

_OLLAMA_CLIENT = None
_THREAD = threading.local()
_LOG_LOCK = threading.Lock()


class UnknownModelError(ValueError):
    pass


def strip_think(text):
    """Remove <think>...</think> reasoning blocks emitted by reasoning models."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:  # opening tag was part of the prompt template
        text = text.split("</think>")[-1]
    if "<think>" in text:  # unterminated reasoning block
        text = text.split("<think>")[0]
    return text.strip()


def fence_bare_command(text, words):
    """
    Wrap an unfenced command reply in its fence: if text has no ```WORD block for any of words and its
    first line is exactly one of words, return "```WORD\n<rest>\n```". Anything else is returned unchanged.
    """
    if any("```" + _w in text for _w in words): return text
    lines = text.strip().split("\n", 1)
    word = lines[0].strip()
    if word not in words: return text
    rest = lines[1].rstrip() if len(lines) > 1 else ""
    if rest.endswith("```"): rest = rest[:-3].rstrip()
    return f"```{word}\n{rest}\n```"


def parse_think(value):
    """YAML/env thinking setting -> True (on), False (off) or None (model default)."""
    if value is None or isinstance(value, bool): return value
    v = str(value).strip().lower()
    if v in ("on", "true", "1", "yes"): return True
    if v in ("off", "false", "0", "no"): return False
    if v in ("default", ""): return None
    raise ValueError(f"Invalid think setting {value!r}: use on, off or default")


def set_thread_think(value):
    """Thinking setting for ollama calls made from this thread (the current phase); None falls back to OLLAMA_THINK."""
    _THREAD.think = parse_think(value)


def resolve_think(think=None):
    """
    Thinking for an ollama call: explicit argument > this thread's phase setting > $OLLAMA_THINK > model default.
    An explicit think="default" forces the model default.
    """
    if think is not None: return parse_think(think)
    if getattr(_THREAD, "think", None) is not None: return _THREAD.think
    try: return parse_think(os.getenv("OLLAMA_THINK"))
    except ValueError: return None


def set_thread_phase(name):
    """Subtask label recorded in the call and malformed-response logs for calls made from this thread."""
    _THREAD.phase = name


def current_phase():
    """This thread's subtask, else $AGENTLAB_PHASE (inherited by forked experiment processes)."""
    return getattr(_THREAD, "phase", None) or os.getenv("AGENTLAB_PHASE")


def log_call(record):
    """Append one model-call record to $AGENTLAB_CALL_LOG (JSONL); no-op when it is unset."""
    path = os.getenv("AGENTLAB_CALL_LOG")
    if not path: return
    try:
        with _LOG_LOCK, open(path, "a") as f: f.write(json.dumps(record) + "\n")
    except Exception as e:
        print(f"Could not log model call: {e}")


def ollama_api_base():
    """Ollama native API root, derived from OLLAMA_BASE_URL (the OpenAI-compatible /v1 endpoint)."""
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/").rsplit("/v1", 1)[0]


def _ollama_client():
    global _OLLAMA_CLIENT
    if _OLLAMA_CLIENT is None:
        _OLLAMA_CLIENT = OpenAI(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",  # any non-empty string
            timeout=float(os.getenv("OLLAMA_TIMEOUT", "1800")),
            max_retries=0)
    return _OLLAMA_CLIENT

def log_malformed(model_str, where, expected, response, stage):
    """Append a response that did not follow the required format to a JSONL log."""
    try:
        with open(os.getenv("AGENTLAB_MALFORMED_LOG", "malformed_responses.jsonl"), "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": current_phase(), "model": model_str,
                                "where": where, "expected": expected, "stage": stage, "response": response}) + "\n")
    except Exception as e:
        print(f"Could not log malformed response: {e}")


# Ollama silently drops the start of a prompt longer than num_ctx (keeping about num_ctx/2 tokens), so a truncated
# prompt reports under half its size. Qwen tokens / cl100k tokens measured 1.04-1.06 on 44k-token prompts.
TRUNCATION_RATIO = 0.6
# output cap (thinking included) for review and scoring calls, so a runaway reasoning reply cannot fill the context
SCORING_MAX_TOKENS = int(os.getenv("AGENTLAB_SCORING_MAX_TOKENS", "16384"))


def context_flags(system_prompt, prompt, prompt_tokens, finish_reason, max_tokens=None, completion_tokens=None):
    """
    (estimate, truncated, context_full, output_cap) for an ollama call.
    @param prompt_tokens: (int) prompt_eval_count reported by Ollama (the full prompt, including cached tokens)
    @param finish_reason: (str) "length": the reply hit max_tokens (output_cap) if one was set and reached, else num_ctx
    @param max_tokens: (int) the call's output cap, None if uncapped
    @param completion_tokens: (int) eval_count reported by Ollama (thinking included)
    """
    estimate = len(encoding.encode(system_prompt + prompt, disallowed_special=()))
    truncated = prompt_tokens is not None and prompt_tokens < TRUNCATION_RATIO * estimate
    stopped = finish_reason == "length"
    output_cap = stopped and max_tokens is not None and completion_tokens is not None and completion_tokens >= max_tokens
    return estimate, truncated, stopped and not output_cap, output_cap


def repair_prompt(prompt, answer, expected):
    return (f"{prompt}\n\nYour previous answer was:\n{answer}\n\n"
            f"Your previous answer did not follow the required format. Reply ONLY with {expected}.")


def query_model_checked(model_str, prompt, system_prompt, is_valid, expected, where="", return_info=False, commands=None, **kwargs):
    """
    query_model + format check: if is_valid(answer) fails, log it and make one repair call.
    The repaired answer is returned even if it is still malformed; callers keep their own failure handling.
    @param is_valid: (callable) str -> bool
    @param expected: (str) description of the required format, used in the repair prompt
    @param where: (str) caller label for the malformed-response log
    @param commands: (list) command words; an unfenced reply whose first line is one of them is fenced before validation
    """
    info = {"first_valid": None, "repaired": False, "final_valid": None, "unfenced_accepted": 0}
    def _ask(_prompt, _stage):
        _answer = strip_think(query_model(model_str, _prompt, system_prompt, log_info={"where": where, "stage": _stage}, **kwargs) or "")
        if commands:
            _fenced = fence_bare_command(_answer, commands)
            if _fenced != _answer: info["unfenced_accepted"] += 1
            _answer = _fenced
        return _answer
    answer = _ask(prompt, "first")
    info["first_valid"] = is_valid(answer)
    if not info["first_valid"]:
        log_malformed(model_str, where, expected, answer, "initial")
        answer = _ask(repair_prompt(prompt, answer, expected), "repair")
        info["repaired"] = True
        if not is_valid(answer): log_malformed(model_str, where, expected, answer, "after_repair")
    info["final_valid"] = is_valid(answer)
    return (answer, info) if return_info else answer


def check_model_backend(model, where="model"):
    """
    Fail early on a model string this fork cannot call: only ollama:<tag> runs. anthropic:<model-id> is reserved for
    hybrid mode and refused until its budget guard and hard caps exist (plan section 2.8); the upstream OpenAI, Gemini
    and DeepSeek backends were removed.
    """
    if isinstance(model, str) and model.startswith("ollama:") and model.split("ollama:", 1)[1]: return
    if isinstance(model, str) and model.startswith("anthropic:"):
        raise ValueError(f"{where}: the anthropic: backend is not implemented yet; it needs the budget guard and hard caps "
                         f"(plan section 2.8) first, so '{model}' cannot be used")
    raise ValueError(f"{where}: unknown model backend {model!r}; only ollama:<tag> is supported "
                     f"(anthropic:<model-id> once plan section 2.8 is built)")


def token_summary():
    return ", ".join(f"{_}: in={TOKENS_IN[_]} out={TOKENS_OUT[_]}" for _ in TOKENS_IN)


def query_model(model_str, prompt, system_prompt, openai_api_key=None, tries=5, timeout=5.0, temp=None, print_cost=True, think=None, log_info=None, max_tokens=None):
    """
    One chat completion from a local Ollama model (model_str "ollama:<tag>"), through its OpenAI-compatible endpoint.
    @param openai_api_key: ignored; still passed by the agents, kept so their calls need no change
    @raise UnknownModelError: for any other backend, before a request is made
    """
    try: check_model_backend(model_str, "query_model")
    except ValueError as e: raise UnknownModelError(str(e))
    log_base = {"phase": current_phase(), "model": model_str, **(log_info or dict())}
    for _ in range(tries):
        usage, resolved_think, t_start = None, None, time.time()
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}]
            kwargs = {"model": model_str.split("ollama:", 1)[1], "messages": messages}
            if temp is not None: kwargs["temperature"] = temp
            # Ollama maps max_tokens to num_predict, which counts every generated token, thinking included
            if max_tokens is not None: kwargs["max_tokens"] = max_tokens
            resolved_think = resolve_think(think)
            if resolved_think is not None: kwargs["reasoning_effort"] = "high" if resolved_think else "none"
            completion = _ollama_client().chat.completions.create(**kwargs)
            usage = completion.usage
            answer = strip_think(completion.choices[0].message.content or "")
            estimate, truncated, context_full, output_cap = context_flags(
                system_prompt, prompt, usage.prompt_tokens if usage else None, completion.choices[0].finish_reason,
                max_tokens, usage.completion_tokens if usage else None)
            if max_tokens is not None: log_base["max_tokens"] = max_tokens
            log_base["prompt_estimate"] = estimate
            label = f"{model_str} {log_base.get('where') or ''} ({log_base.get('phase') or 'no subtask'})"
            if truncated:
                log_base["truncated"] = True
                print(f"WARNING TRUNCATED: {label}: prompt is ~{estimate} tokens but Ollama evaluated {usage.prompt_tokens}; "
                      f"the start of the prompt (system prompt) was dropped. Raise OLLAMA_CONTEXT_LENGTH or shorten the prompt.")
            if output_cap:
                log_base["output_cap"] = True
                print(f"WARNING OUTPUT_CAP: {label}: the reply stopped at the {max_tokens}-token output cap (thinking included) "
                      f"after {usage.completion_tokens} tokens (prompt {usage.prompt_tokens}); it is cut off.")
            if context_full:
                log_base["context_full"] = True
                print(f"WARNING CONTEXT_FULL: {label}: the reply stopped at the context limit after "
                      f"{usage.completion_tokens if usage else '?'} tokens (prompt {usage.prompt_tokens if usage else '?'}); it is cut off.")

            # exact counts reported by Ollama; cl100k estimate if it sent no usage
            if usage is not None: tokens_in, tokens_out = usage.prompt_tokens, usage.completion_tokens
            else:
                tokens_in = len(encoding.encode(system_prompt + prompt, disallowed_special=()))
                tokens_out = len(encoding.encode(answer, disallowed_special=()))
            TOKENS_IN[model_str] = TOKENS_IN.get(model_str, 0) + (tokens_in or 0)
            TOKENS_OUT[model_str] = TOKENS_OUT.get(model_str, 0) + (tokens_out or 0)
            if print_cost: print(f"Tokens so far: {token_summary()}")
            log_call({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **log_base, "think": resolved_think, "ok": True,
                      "seconds": round(time.time() - t_start, 2), "tokens_in": tokens_in, "tokens_out": tokens_out})
            return answer
        except Exception as e:
            log_call({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **log_base, "think": resolved_think, "ok": False,
                      "seconds": round(time.time() - t_start, 2), "error": str(e)[:300]})
            print("Inference Exception:", e)
            time.sleep(timeout)
            continue
    raise Exception("Max retries: timeout")
