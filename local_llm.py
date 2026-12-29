"""Ollama agent for small local models.

Small models (qwen3:4b) tend to think aloud at length and never reach the JSON answer. Here a call without
tools is made in Ollama's JSON mode, where the output is constrained to valid JSON from the first token, with
a hard cap on output length. Calls with tools run through the stock loop; if its final text is not JSON, one
constrained call on the original prompt replaces it.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines"))
import llm as llm_module  # noqa: E402
from agent_prompts import parse_final  # noqa: E402


class _Sampling:
    """Wraps the Ollama client so every chat call, the stock tool loop's included, uses our sampling options.
    Ollama samples at the model's default temperature unless told otherwise, so two runs of the same item
    can differ a lot; a fixed seed and a low temperature make a run repeatable."""

    def __init__(self, client, options):
        self._client, self._options = client, options

    def chat(self, **kw):
        kw["options"] = {**(kw.get("options") or {}), **self._options}
        return self._client.chat(**kw)

    def __getattr__(self, name):
        return getattr(self._client, name)


class LocalAgent(llm_module.Agent):
    def __init__(self, model=None, effort=None, max_out=2000, temperature=None, seed=None):
        super().__init__("ollama", model, effort)
        self.max_out = max_out
        self.sampling = {k: v for k, v in (("temperature", temperature), ("seed", seed)) if v is not None}
        if self.sampling:
            self.client = _Sampling(self.client, self.sampling)

    def _json_call(self, system, user):
        if self.model.startswith("qwen3"):
            user += "\n\n/no_think"                       # Qwen3's switch for skipping the reasoning phase
        resp = self.client.chat(model=self.model, format="json", think=False,
                                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                options={"num_ctx": llm_module.OLLAMA_NUM_CTX, "num_predict": self.max_out, "temperature": 0.2})
        trace = {"steps": 0, "input_tokens": resp.prompt_eval_count or 0, "output_tokens": resp.eval_count or 0,
                 "stop_reason": resp.done_reason, "hit_cap": False, "model": self.model, "cost_usd": 0.0}
        return resp.message.content or "", trace

    def run(self, system, user, tools=None, call_tool=None, max_tool_calls=15):
        if not tools:
            return self._json_call(system, user)
        text, trace = super().run(system, user, tools, call_tool, max_tool_calls)
        if parse_final(text) is None:
            text2, t2 = self._json_call(system, user)
            trace["input_tokens"] += t2["input_tokens"]
            trace["output_tokens"] += t2["output_tokens"]
            trace["json_fallback"] = True
            return text2, trace
        return text, trace
