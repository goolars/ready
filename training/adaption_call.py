"""One Adaption inference call that respects the account's rate limit.

Adaption limits inference requests per minute per account (not documented; a 429 says "Retry after N seconds"). The
SDK's default is two quick retries, which burns the budget and then fails. Here a 429 waits exactly as long as the
server asks (plus a little jitter, so parallel workers do not return together), and other errors back off a few
times. Returns the output text, or "" if the call keeps failing.
"""
import re, sys, time, random
from adaption import Adaption, RateLimitError

_client = None


def respond(model, input, instructions=None, max_output_tokens=600, temperature=0.3, timeout=240, max_waits=40,
            think=False):
    """think=True leaves the model's own reasoning on (judging); otherwise it is switched off where the model has it."""
    global _client
    if _client is None:
        _client = Adaption(max_retries=0)
    off = not think and model.startswith(("qwen", "glm", "deepseek", "nemotron"))
    kw = {"extra_body": {"reasoning": {"effort": "none"}}} if off else {}
    if instructions:
        kw["instructions"] = instructions
    errors = 0
    for _ in range(max_waits):
        try:
            return _client.responses.create(model=model, input=input, max_output_tokens=max_output_tokens,
                                            temperature=temperature, timeout=timeout, **kw).output_text or ""
        except RateLimitError as e:
            m = re.search(r"[Rr]etry after (\d+)", str(e))
            print(f"rate limit on {model}: waiting {m.group(1) if m else 20} s", file=sys.stderr, flush=True)
            time.sleep((int(m.group(1)) if m else 20) + random.uniform(0.5, 4))
        except Exception:
            errors += 1
            if errors > 3:
                return ""
            time.sleep(5 * errors)
    return ""
