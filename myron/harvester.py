"""First-class verified distillation harvester with adaptive speed/yield routing, straggler hedging, thinking-budget enforcement, live flight-recorder telemetry, and hot-reloadable runtime control."""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import hashlib
import inspect
import json
import os
import random
import re
import signal
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Protocol, Sequence

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
_ANSWER_TAG_MARKERS = ("<hex>", "<code>", "\\boxed{")
# How _process_one records an attempt that has no complete reply. Any other attempt is the reply itself.
_CALL_ERROR_RE = re.compile(r"(turn_\d+|guided)_error:")
# Attempts that no verifier can admit, and what the verifier, the diagnostic or the hint function raised.
_INADMISSIBLE_RE = re.compile(r"(turn_\d+|guided)_\w+_(cutoff|error):|guided_short_derivation:")
_STEP_ERROR_RE = re.compile(r"(?:(?:turn_\d+|guided)_)?(verifier|diagnostic|hint|compaction)_error:")
_DIAGNOSTIC_ERROR_RE = re.compile(r"turn_(\d+)_diagnostic_error:")
_CUT_REPLY_RE = re.compile(r"turn_\d+_(\w+_cutoff):")
_DEFERRED = "deferred_by_control_or_deadline"
# How long a call that was cut may still take to come back by itself. A reply that is there by then is paid for and kept.
_CUT_GRACE_S = 0.5
# A server that enforces thinking_budget ends reasoning at the budget and still finishes with "stop".
# Reasoning that reaches this fraction of the budget is treated as cut by it.
_BUDGET_REACHED_FRACTION = 0.95


def _reasoning_tokens(usage: Mapping[str, Any] | None, reasoning_text: str) -> int:
    """Reasoning token count from usage.completion_tokens_details, else a high estimate (3 chars per token)."""
    det = (usage or {}).get("completion_tokens_details") or {}
    rt = det.get("reasoning_tokens") if isinstance(det, Mapping) else None
    if rt is not None:
        return int(rt)
    return -(-len(reasoning_text) // 3)


def _budget_cutoff_reason(budget_sent: int | None, usage: Mapping[str, Any] | None, reasoning_text: str) -> str:
    if budget_sent is None or budget_sent <= 0 or not reasoning_text:
        return ""
    if _reasoning_tokens(usage, reasoning_text) >= _BUDGET_REACHED_FRACTION * budget_sent:
        return "thinking_budget"
    return ""


def _join_deltas(parts: Sequence[str]) -> str:
    """The text of a stream. A server may cut an emoji into two deltas, a surrogate each, which only UTF-16 puts together."""
    return "".join(parts).encode("utf-16", "surrogatepass").decode("utf-16", "surrogatepass")


def _back_off(seconds: float, cancel_event: threading.Event | None) -> None:
    """Wait before a retry. Cancelling the call ends the wait."""
    (cancel_event or threading.Event()).wait(seconds)


@dataclass(frozen=True)
class ChatCompletionResult:
    content: str
    reasoning_content: str = ""
    model_used: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    top_logprobs: list[dict[str, float]] | None = None
    # "length": the server stopped at max_tokens (finish_reason == "length"), the text is truncated.
    # "thinking_budget": a thinking_budget was sent and the reasoning reached it, so it was cut short.
    cutoff_reason: str = ""

    def combined_think_response(self) -> str:
        rc = self.reasoning_content.strip()
        ans = self.content.strip()
        if rc and "<think>" not in ans.lower():
            return f"<think>\n{rc}\n</think>\n\n{ans}"
        return ans


class ThinkingBudgetExceeded(RuntimeError):
    """Every model of a call reasoned past the thinking budget, so the client stopped the streams without an answer."""


class ChatCompletionClient(Protocol):
    """What the harvester calls.

    A client whose `complete` also has a `cancel_event` gets the other arguments of OpenAICompatibleHarvestClient.complete
    too. If it names `progress_hook`, it has to call it with 0 each time that a request goes out, and with the tokens so
    far, at least 1, once the server has the request. The receipt counts a call that was cut by what the hook has heard.
    """

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        enable_thinking: bool,
        top_logprobs: int | None = None,
    ) -> ChatCompletionResult: ...


class TokenBucketGovernor:
    """Thread-safe requests-per-minute (RPM) and tokens-per-minute (TPM) rate limiter with hot-update support."""

    def __init__(self, rpm_limit: int = 0, tpm_limit: int = 0) -> None:
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self._lock = threading.Lock()
        self._req_timestamps: list[float] = []
        self._tok_ledger: list[tuple[float, int]] = []

    def update_limits(self, rpm_limit: int | None = None, tpm_limit: int | None = None) -> None:
        with self._lock:
            if rpm_limit is not None:
                self.rpm_limit = int(rpm_limit)
            if tpm_limit is not None:
                self.tpm_limit = int(tpm_limit)

    def current_utilization(self) -> dict[str, float]:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            reqs = sum(1 for t in self._req_timestamps if t > cutoff)
            toks = sum(n for t, n in self._tok_ledger if t > cutoff)
            rpm_u = (reqs / float(self.rpm_limit)) if self.rpm_limit > 0 else 0.0
            tpm_u = (toks / float(self.tpm_limit)) if self.tpm_limit > 0 else 0.0
        return {
            "rpm_used_last_60s": float(reqs),
            "tpm_used_last_60s": float(toks),
            "rpm_utilization": round(rpm_u, 4),
            "tpm_utilization": round(tpm_u, 4),
        }

    def acquire(
        self,
        estimated_tokens: int = 500,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if self.rpm_limit <= 0 and self.tpm_limit <= 0:
            return
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("cancelled_while_acquiring_rate_limit")
            wait_s = 0.0
            now = time.monotonic()
            cutoff = now - 60.0
            with self._lock:
                self._req_timestamps = [t for t in self._req_timestamps if t > cutoff]
                self._tok_ledger = [(t, n) for t, n in self._tok_ledger if t > cutoff]

                if self.rpm_limit > 0 and len(self._req_timestamps) >= self.rpm_limit:
                    wait_s = max(wait_s, self._req_timestamps[0] - cutoff + 0.02)
                cur_toks = sum(n for _, n in self._tok_ledger)
                if self.tpm_limit > 0 and self._tok_ledger and (cur_toks + estimated_tokens) > self.tpm_limit:
                    wait_s = max(wait_s, self._tok_ledger[0][0] - cutoff + 0.05)

                if wait_s <= 0.0:
                    self._req_timestamps.append(now)
                    if self.tpm_limit > 0:
                        self._tok_ledger.append((now, estimated_tokens))
                    return
            time.sleep(min(wait_s, 0.25))

    def record_actual_delta(self, delta_tokens: int) -> None:
        if self.tpm_limit <= 0 or delta_tokens == 0:
            return
        with self._lock:
            self._tok_ledger.append((time.monotonic(), delta_tokens))


class QwenSubscriptionTokenProvider:
    """Thread-safe OAuth2 bearer token provider for `~/.qwen/subscription_credentials.json` (`https://api.qwen.ai/compatible-mode/v1`)."""

    DEFAULT_BASE_URL = "https://api.qwen.ai/compatible-mode/v1"
    DEFAULT_USER_AGENT = "QwenCode/0.28.4 (linux; x64)"

    def __init__(
        self,
        credentials_path: Path | None = None,
        qwen_code_chunk_js: Path | None = None,
    ) -> None:
        self.credentials_path = credentials_path or (Path.home() / ".qwen" / "subscription_credentials.json")
        self.qwen_code_chunk_js = qwen_code_chunk_js
        self._lock = threading.Lock()
        self._cached_token: str = ""
        self._cached_expires_at_ms: int = 0

    def __call__(self, force_refresh: bool = False) -> str:
        return self.get_token(force_refresh=force_refresh)

    def get_token(self, force_refresh: bool = False) -> str:
        now_ms = int(time.time() * 1000)
        with self._lock:
            if not force_refresh and self._cached_token and self._cached_expires_at_ms > now_ms + 45_000:
                return self._cached_token

            if not self.credentials_path.exists():
                raise RuntimeError(
                    f"Qwen subscription credentials not found at {self.credentials_path}; sign in via `qwen` CLI first."
                )

            data = json.loads(self.credentials_path.read_text(encoding="utf-8"))
            toks = data.get("tokens") or {}
            exp_ms = int(toks.get("expiresAt", 0))
            cur_access = str(toks.get("access_token", ""))
            if not force_refresh and cur_access and exp_ms > now_ms + 45_000:
                self._cached_token = cur_access
                self._cached_expires_at_ms = exp_ms
                return cur_access

            # Refresh via official qwen-code Node session manager when present (preserves proper-lockfile & revision),
            # else direct OAuth2 refresh_token exchange against auth.qwen.ai/api/oauth/token.
            node_bin = Path.home() / ".local" / "lib" / "qwen-code" / "node" / "bin" / "node"
            chunks_dir = Path.home() / ".local" / "lib" / "qwen-code" / "lib" / "chunks"
            chunk_js = self.qwen_code_chunk_js
            if chunk_js is None and chunks_dir.exists():
                matches = sorted(chunks_dir.glob("chunk-*.js"))
                for cand in matches:
                    try:
                        txt = cand.read_text(encoding="utf-8", errors="ignore")
                        if "var QwenSubscriptionSession=class" in txt or "class QwenSubscriptionSession" in txt:
                            chunk_js = cand
                            break
                    except Exception:
                        continue

            if node_bin.exists() and chunk_js is not None and chunk_js.exists():
                import subprocess

                rej_arg = json.dumps(cur_access if force_refresh else "")
                script = (
                    f'import {{ QwenSubscriptionSession }} from {json.dumps(str(chunk_js))}; '
                    f'const s = new QwenSubscriptionSession(); '
                    f'const tok = await s.getAccessToken(undefined, {rej_arg} || undefined); '
                    f'process.stdout.write(tok);'
                )
                refreshed_tok = subprocess.check_output(
                    [str(node_bin), "--input-type=module", "-e", script],
                    timeout=30,
                ).decode("utf-8").strip()
                reloaded = json.loads(self.credentials_path.read_text(encoding="utf-8"))
                self._cached_token = refreshed_tok
                self._cached_expires_at_ms = int((reloaded.get("tokens") or {}).get("expiresAt", now_ms + 600_000))
                return self._cached_token

            auth_base = str(data.get("baseUrl", "https://auth.qwen.ai")).rstrip("/")
            client_id = str(data.get("clientId", "qwen-code-cli"))
            refresh_tok = str(toks.get("refresh_token", ""))
            if not refresh_tok:
                raise RuntimeError("Missing refresh_token in Qwen subscription_credentials.json")

            form = urllib.parse.urlencode(
                {
                    "grant_type": "refresh_token",
                    "client_id": client_id,
                    "refresh_token": refresh_tok,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{auth_base}/api/oauth/token",
                data=form,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/x-www-form-urlencoded",
                    "User-Agent": self.DEFAULT_USER_AGENT,
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                new_toks = json.loads(resp.read().decode("utf-8"))
            new_exp = int(time.time() * 1000) + int(new_toks["expires_in"]) * 1000
            new_toks["expiresAt"] = new_exp
            data["tokens"] = new_toks
            tmp_p = self.credentials_path.parent / f".{self.credentials_path.name}.tmp.{os.getpid()}"
            tmp_p.write_text(json.dumps(data), encoding="utf-8")
            os.chmod(tmp_p, 0o600)
            os.replace(tmp_p, self.credentials_path)
            self._cached_token = str(new_toks["access_token"])
            self._cached_expires_at_ms = new_exp
            return self._cached_token


@dataclass
class _ModelBanditState:
    calls: int = 0
    in_flight: int = 0
    timeouts_or_cutoffs: int = 0
    verify_attempts: int = 0
    verify_passes: int = 0
    ewma_tok_per_s: float = 95.0
    ewma_latency_ms: float = 4000.0
    supports_thinking_budget_param: bool = True
    requires_thinking: bool = False


class OpenAICompatibleHarvestClient:
    """OpenAI / DashScope / vLLM / SGLang / oMLX client with EWMA speed+yield routing, SSE thinking-budget cutoff, and hot model quarantine."""

    def __init__(
        self,
        base_url: str,
        api_key: str | Callable[[bool], str],
        model: str | Sequence[str],
        timeout_s: float = 35.0,
        max_http_retries: int = 2,
        governor: TokenBucketGovernor | None = None,
        use_streaming: bool = True,
        stripe_models: bool = True,
        adaptive_routing: bool = True,
        user_agent: str = "myron-harvester/0.2",
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.user_agent = user_agent
        if isinstance(model, str):
            self.model_cascade: tuple[str, ...] = (model,)
        else:
            self.model_cascade = tuple(model)
        if not self.model_cascade:
            raise ValueError("model_cascade must contain at least one model ID")
        self.timeout_s = timeout_s
        self.max_http_retries = max_http_retries
        self.governor = governor or TokenBucketGovernor()
        self.use_streaming = use_streaming
        self.stripe_models = stripe_models
        self.adaptive_routing = adaptive_routing
        self._exhausted_models: set[str] = set()
        self._disabled_models: set[str] = set()
        self._stats: dict[str, _ModelBanditState] = {m: _ModelBanditState() for m in self.model_cascade}
        self._thinking_budget_cutoffs = 0
        self._rr_counter = 0
        # Reentrant: best_capable_tok_per_s falls back to max_observed_tok_per_s under the lock.
        self._lock = threading.RLock()

    def set_disabled_models(self, disabled: Sequence[str]) -> None:
        with self._lock:
            self._disabled_models = set(disabled)

    @property
    def enabled_models(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(m for m in self.model_cascade if m not in self._disabled_models)

    @property
    def thinking_budget_cutoffs(self) -> int:
        with self._lock:
            return self._thinking_budget_cutoffs

    def record_verify_outcome(self, model_id: str, passed: bool) -> None:
        if not model_id:
            return
        with self._lock:
            st = self._stats.get(model_id)
            if st is not None:
                st.verify_attempts += 1
                if passed:
                    st.verify_passes += 1

    def snapshot_model_telemetry(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            out: dict[str, dict[str, Any]] = {}
            for m, st in self._stats.items():  # the cascade, then the compaction models that are not in it
                pass_rate = (
                    st.verify_passes / float(st.verify_attempts)
                    if st.verify_attempts > 0
                    else 1.0
                )
                out[m] = {
                    "calls": st.calls,
                    "in_flight": st.in_flight,
                    "timeouts_or_cutoffs": st.timeouts_or_cutoffs,
                    "verify_attempts": st.verify_attempts,
                    "verify_passes": st.verify_passes,
                    "verify_pass_rate": round(pass_rate, 4),
                    "ewma_tok_per_s": round(st.ewma_tok_per_s, 2),
                    "ewma_latency_ms": round(st.ewma_latency_ms, 1),
                    "exhausted": m in self._exhausted_models,
                    "disabled": m in self._disabled_models,
                }
            return out

    def best_capable_tok_per_s(self) -> float:
        with self._lock:
            capable = [
                self._stats[m].ewma_tok_per_s
                for m in self.model_cascade
                if m not in self._exhausted_models
                and m not in self._disabled_models
                and (self._stats[m].verify_attempts == 0 or self._stats[m].verify_passes > 0)
            ]
            if capable:
                return max(capable)
            return self.max_observed_tok_per_s()

    def max_observed_tok_per_s(self) -> float:
        with self._lock:
            avail = [
                self._stats[m].ewma_tok_per_s
                for m in self.model_cascade
                if m not in self._exhausted_models and m not in self._disabled_models
            ]
            return max(avail) if avail else 95.0

    def _select_ordered_models(
        self,
        *,
        enable_thinking: bool,
        preferred_models: Sequence[str] | None = None,
        exclude_models: Sequence[str] | None = None,
        ignore_disabled_for_preferred: bool = False,
    ) -> list[str]:
        excl = set(exclude_models or ())
        pref_allow = set(preferred_models or ()) if ignore_disabled_for_preferred else set()
        with self._lock:
            cascade = self.model_cascade
            if ignore_disabled_for_preferred:  # the compaction tier, which may name a model that does not solve
                cascade += tuple(m for m in preferred_models or () if m not in cascade)
                for m in cascade:
                    self._stats.setdefault(m, _ModelBanditState())
            avail = [
                m
                for m in cascade
                if m not in self._exhausted_models
                and (m not in self._disabled_models or m in pref_allow)
                and m not in excl
                and not (not enable_thinking and self._stats[m].requires_thinking)
            ]
            if not avail:
                avail = [
                    m
                    for m in self.model_cascade
                    if m not in self._exhausted_models and m not in self._disabled_models
                ]
            if not avail:
                avail = list(self.model_cascade)

            def _score(m_id: str) -> float:
                st = self._stats[m_id]
                pass_r = (st.verify_passes + 1.0) / float(st.verify_attempts + 2.0)
                timeout_pen = 1.0 / (1.0 + 0.45 * st.timeouts_or_cutoffs)
                load_pen = 1.0 / (1.0 + 0.12 * st.in_flight)
                # Zero-floor pass-rate weighting: a fast 0%-accurate model yields 0 verified traces/s!
                return st.ewma_tok_per_s * (pass_r ** 1.5) * timeout_pen * load_pen

            if preferred_models:
                pref_set = [m for m in preferred_models if m in avail]
                rest_set = [m for m in avail if m not in pref_set]
            else:
                pref_set = list(avail)
                rest_set = []

            if self.adaptive_routing and len(pref_set) > 1:
                # Warm-start exploration: stripe until models have at least 1 measurement, then rank by EWMA speed*yield
                unprobed = [m for m in pref_set if self._stats[m].calls == 0]
                if unprobed and self.stripe_models:
                    off = self._rr_counter % len(pref_set)
                    self._rr_counter += 1
                    pref_set = pref_set[off:] + pref_set[:off]
                else:
                    pref_set.sort(key=_score, reverse=True)
                rest_set.sort(key=_score, reverse=True)
            elif self.stripe_models and len(pref_set) > 1:
                off = self._rr_counter % len(pref_set)
                self._rr_counter += 1
                pref_set = pref_set[off:] + pref_set[:off]

            return pref_set + rest_set

    def _cutoff_reason(
        self,
        finish_reason: str,
        budget_param_sent: bool,
        thinking_budget_tokens: int | None,
        usage: Mapping[str, Any] | None,
        reasoning_text: str,
    ) -> str:
        if finish_reason == "length":
            return "length"
        why = _budget_cutoff_reason(thinking_budget_tokens if budget_param_sent else None, usage, reasoning_text)
        if why:
            with self._lock:
                self._thinking_budget_cutoffs += 1
        return why

    def _mark_exhausted(self, model_id: str) -> None:
        with self._lock:
            self._exhausted_models.add(model_id)

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        enable_thinking: bool,
        top_logprobs: int | None = None,
        thinking_budget_tokens: int | None = None,
        max_stream_seconds: float | None = None,
        min_tok_per_s: float = 0.0,
        cancel_event: threading.Event | None = None,
        preferred_models: Sequence[str] | None = None,
        exclude_models: Sequence[str] | None = None,
        ignore_disabled_for_preferred: bool = False,
        progress_hook: Callable[[str, int], None] | None = None,
    ) -> ChatCompletionResult:
        budget_est = thinking_budget_tokens if (enable_thinking and thinking_budget_tokens) else max_tokens
        est_tok = sum(len(m.get("content", "")) // 4 for m in messages) + min(max(128, budget_est), 900)
        last_err_detail = "unknown"
        over_budget: set[str] = set()

        ordered_models = self._select_ordered_models(
            enable_thinking=enable_thinking,
            preferred_models=preferred_models,
            exclude_models=exclude_models,
            ignore_disabled_for_preferred=ignore_disabled_for_preferred,
        )

        for model_id in ordered_models:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("harvest_call_cancelled")

            include_thinking_param = True
            with self._lock:
                include_budget_param = (
                    enable_thinking
                    and thinking_budget_tokens is not None
                    and thinking_budget_tokens > 0
                    and self._stats[model_id].supports_thinking_budget_param
                )

            refreshed_401_once = False
            for attempt in range(self.max_http_retries):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("harvest_call_cancelled")

                bearer_tok = self.api_key(False) if callable(self.api_key) else self.api_key

                http_max_tokens = (
                    max_tokens + int(thinking_budget_tokens)
                    if (enable_thinking and thinking_budget_tokens is not None and thinking_budget_tokens > 0)
                    else max_tokens
                )
                # Reserve the estimate; record_actual_delta below corrects the ledger by (actual - est_tok).
                self.governor.acquire(est_tok, cancel_event=cancel_event)
                payload: dict[str, Any] = {
                    "model": model_id,
                    "messages": [dict(m) for m in messages],
                    "temperature": temperature,
                    "max_tokens": http_max_tokens,
                }
                if include_thinking_param:
                    payload["enable_thinking"] = enable_thinking
                if include_budget_param and thinking_budget_tokens is not None:
                    payload["thinking_budget"] = int(thinking_budget_tokens)

                use_sse = self.use_streaming and (top_logprobs is None or top_logprobs <= 0)
                if use_sse:
                    payload["stream"] = True
                    payload["stream_options"] = {"include_usage": True}
                elif top_logprobs is not None and top_logprobs > 0 and not enable_thinking:
                    payload["logprobs"] = True
                    payload["top_logprobs"] = top_logprobs

                body = json.dumps(payload).encode("utf-8")
                sock_timeout = (
                    min(self.timeout_s, max_stream_seconds + 2.0)
                    if (max_stream_seconds is not None and max_stream_seconds > 0)
                    else self.timeout_s
                )
                t0 = time.perf_counter()
                est_stream_toks = 0
                with self._lock:
                    self._stats[model_id].in_flight += 1
                if progress_hook is not None:
                    progress_hook(model_id, 0)
                try:
                    req = urllib.request.Request(
                        self.endpoint,
                        data=body,
                        headers={
                            "Authorization": f"Bearer {bearer_tok}",
                            "Content-Type": "application/json",
                            "User-Agent": self.user_agent,
                        },
                    )
                    if use_sse:
                        content_parts: list[str] = []
                        reason_parts: list[str] = []
                        reason_chars = 0
                        content_chars = 0
                        chunk_idx = 0
                        p_tok = 0
                        c_tok = 0
                        finish_reason = ""
                        sse_usage: dict[str, Any] = {}
                        with urllib.request.urlopen(req, timeout=sock_timeout) as resp:
                            est_stream_toks = 1  # the server has the prompt, so the call counts from here on
                            for raw_ln in resp:
                                if cancel_event is not None and cancel_event.is_set():
                                    raise InterruptedError("harvest_stream_cancelled")

                                elapsed_s = time.perf_counter() - t0
                                if max_stream_seconds is not None and max_stream_seconds > 0 and elapsed_s > max_stream_seconds:
                                    raise TimeoutError(f"max_stream_seconds_exceeded({elapsed_s:.1f}s>{max_stream_seconds:.1f}s)")

                                ln = raw_ln.decode("utf-8", errors="replace").strip()
                                if not ln.startswith("data:"):
                                    continue
                                data_s = ln[5:].strip()
                                if not data_s or data_s == "[DONE]":
                                    continue
                                ev = json.loads(data_s)
                                u_ev = ev.get("usage")
                                if isinstance(u_ev, dict):
                                    sse_usage = u_ev
                                    p_tok = int(u_ev.get("prompt_tokens", p_tok))
                                    c_tok = int(u_ev.get("completion_tokens", c_tok))
                                choices = ev.get("choices") or []
                                if choices:
                                    fr_ev = choices[0].get("finish_reason")
                                    if fr_ev:
                                        finish_reason = str(fr_ev)
                                    delta = choices[0].get("delta") or {}
                                    rc_d = delta.get("reasoning_content")
                                    if rc_d:
                                        rc_s = str(rc_d)
                                        reason_parts.append(rc_s)
                                        reason_chars += len(rc_s)
                                    c_d = delta.get("content")
                                    if c_d:
                                        c_s = str(c_d)
                                        content_parts.append(c_s)
                                        content_chars += len(c_s)

                                chunk_idx += 1
                                est_stream_toks = max(1, (reason_chars + content_chars) // 4)
                                if progress_hook is not None and chunk_idx % 12 == 1:
                                    progress_hook(model_id, est_stream_toks)

                                # Hard client-side SSE thinking-budget cutoff when server ignores thinking_budget!
                                if (
                                    enable_thinking
                                    and thinking_budget_tokens is not None
                                    and thinking_budget_tokens > 0
                                    and content_chars == 0
                                    and (reason_chars // 4) > int(thinking_budget_tokens * 1.35)
                                ):
                                    with self._lock:
                                        self._thinking_budget_cutoffs += 1
                                    over_budget.add(model_id)
                                    raise TimeoutError(
                                        f"sse_thinking_budget_cutoff({reason_chars // 4}>{thinking_budget_tokens})"
                                    )

                                # Hard stalled-stream tok/s cutoff after 10s TTFT grace window
                                if (
                                    min_tok_per_s > 0.0
                                    and elapsed_s > 10.0
                                    and (est_stream_toks / elapsed_s) < min_tok_per_s
                                ):
                                    raise TimeoutError(
                                        f"sse_stalled_below_min_tok_s({est_stream_toks / elapsed_s:.1f}<{min_tok_per_s})"
                                    )

                        dt_s = max(1e-4, time.perf_counter() - t0)
                        dt_ms = dt_s * 1000.0
                        full_c, full_r = _join_deltas(content_parts), _join_deltas(reason_parts)
                        if c_tok == 0:
                            c_tok = max(1, (len(full_c) + len(full_r)) // 4)
                        self.governor.record_actual_delta((p_tok + c_tok) - est_tok)
                        obs_tps = c_tok / dt_s
                        with self._lock:
                            st = self._stats[model_id]
                            st.calls += 1
                            st.ewma_tok_per_s = (
                                obs_tps if st.calls == 1 else (0.70 * st.ewma_tok_per_s + 0.30 * obs_tps)
                            )
                            st.ewma_latency_ms = (
                                dt_ms if st.calls == 1 else (0.70 * st.ewma_latency_ms + 0.30 * dt_ms)
                            )
                        return ChatCompletionResult(
                            content=full_c,
                            reasoning_content=full_r,
                            model_used=model_id,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            latency_ms=round(dt_ms, 2),
                            top_logprobs=None,
                            cutoff_reason=self._cutoff_reason(
                                finish_reason, include_budget_param, thinking_budget_tokens, sse_usage, full_r
                            ),
                        )

                    with urllib.request.urlopen(req, timeout=sock_timeout) as resp:
                        est_stream_toks = 1  # as above
                        raw = json.loads(resp.read().decode("utf-8"))
                    dt_s = max(1e-4, time.perf_counter() - t0)
                    dt_ms = dt_s * 1000.0
                    choice = raw["choices"][0]
                    msg = choice.get("message", {})
                    usage = raw.get("usage", {})
                    p_tok = int(usage.get("prompt_tokens", 0))
                    c_tok = int(usage.get("completion_tokens", 0))
                    self.governor.record_actual_delta((p_tok + c_tok) - est_tok)

                    extracted_lp: list[dict[str, float]] | None = None
                    lp_obj = choice.get("logprobs")
                    if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list):
                        extracted_lp = []
                        for pos in lp_obj["content"]:
                            top_list = pos.get("top_logprobs") or []
                            extracted_lp.append({str(e["token"]): float(e["logprob"]) for e in top_list})

                    obs_tps = max(1, c_tok) / dt_s
                    with self._lock:
                        st = self._stats[model_id]
                        st.calls += 1
                        st.ewma_tok_per_s = (
                            obs_tps if st.calls == 1 else (0.70 * st.ewma_tok_per_s + 0.30 * obs_tps)
                        )
                        st.ewma_latency_ms = (
                            dt_ms if st.calls == 1 else (0.70 * st.ewma_latency_ms + 0.30 * dt_ms)
                        )

                    return ChatCompletionResult(
                        content=str(msg.get("content") or ""),
                        reasoning_content=str(msg.get("reasoning_content") or ""),
                        model_used=model_id,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        latency_ms=round(dt_ms, 2),
                        top_logprobs=extracted_lp,
                        cutoff_reason=self._cutoff_reason(
                            str(choice.get("finish_reason") or ""), include_budget_param, thinking_budget_tokens,
                            usage, str(msg.get("reasoning_content") or ""),
                        ),
                    )
                except InterruptedError:
                    raise
                except urllib.error.HTTPError as e:
                    err_body = ""
                    try:
                        err_body = e.read().decode("utf-8", errors="replace")[:260]
                    except Exception:
                        err_body = ""
                    last_err_detail = f"HTTP {e.code} on {model_id}: {err_body}"

                    if e.code == 401 and callable(self.api_key) and not refreshed_401_once:
                        refreshed_401_once = True
                        self.api_key(True)
                        continue

                    if e.code in (403, 404) or (e.code != 429 and "quota" in err_body.lower()):
                        self._mark_exhausted(model_id)
                        break

                    if e.code == 400 and "thinking_budget" in err_body.lower() and include_budget_param:
                        with self._lock:
                            self._stats[model_id].supports_thinking_budget_param = False
                        include_budget_param = False
                        continue

                    if e.code == 400 and "enable_thinking" in err_body.lower():
                        if not enable_thinking:
                            with self._lock:
                                self._stats[model_id].requires_thinking = True
                            break
                        if include_thinking_param:
                            include_thinking_param = False
                            continue
                        break

                    if e.code == 429:
                        retry_hdr = e.headers.get("Retry-After") if e.headers is not None else None
                        wait_429 = (
                            min(20.0, max(0.5, float(retry_hdr)))
                            if (retry_hdr and retry_hdr.strip().replace(".", "", 1).isdigit())
                            else min(12.0, (1.6 ** attempt) + random.uniform(0.35, 1.10))
                        )
                        _back_off(wait_429, cancel_event)
                        continue

                    if e.code in (500, 502, 503, 504):
                        _back_off((1.4 ** attempt) + random.uniform(0.05, 0.35), cancel_event)
                        continue
                    break
                except Exception as e:
                    last_err_detail = f"{type(e).__name__} on {model_id}: {str(e)[:140]}"
                    with self._lock:
                        self._stats[model_id].timeouts_or_cutoffs += 1
                    # Fail over immediately to next model in cascade on stream cutoff or socket timeout!
                    if isinstance(e, TimeoutError):  # after the request went out: a connection that fails is a URLError
                        est_stream_toks = est_stream_toks or 1
                        break
                    _back_off((1.3 ** attempt) + random.uniform(0.05, 0.25), cancel_event)
                finally:
                    if progress_hook is not None and est_stream_toks:  # what a call that was cut has cost
                        progress_hook(model_id, est_stream_toks)
                    with self._lock:
                        self._stats[model_id].in_flight = max(0, self._stats[model_id].in_flight - 1)

        failure = ThinkingBudgetExceeded if over_budget.issuperset(ordered_models) else RuntimeError
        raise failure(f"Harvest cascade exhausted ({ordered_models}); last error: {last_err_detail}")


@dataclass(frozen=True)
class HarvestPolicyConfig:
    max_concurrency: int = 16
    temperature_ladder: tuple[float, ...] = (0.0, 0.25, 0.50)
    enable_teacher_thinking: bool = True
    # Output cap per solve call (answer tokens; the thinking budget is added on top when thinking is on).
    # Sized for full teacher reasoning: Qwen3 recommends 32,768 output tokens. A call that hits the cap
    # comes back with cutoff_reason == "length" and is never admitted.
    max_solve_tokens: int = 32768
    # > 0 rewrites verified <think> traces longer than this many words with a compaction call.
    # Off by default: teacher reasoning is kept verbatim.
    cot_max_words: int = 0
    max_compact_tokens: int = 750
    fallback_policy: str = "strict_teacher_only"  # "strict_teacher_only" | "oracle_guided_teacher"
    top_logprobs: int | None = None
    # Ask again for every cached rejection. A change of teacher settings does that by itself, but a change of model
    # counts only when the client has `enabled_models` or `model_cascade`.
    retry_unsolved_cache: bool = False
    recompact_overbudget_cache: bool = True
    # Ceiling & runtime control-plane parameters:
    turn_thinking_schedule: tuple[bool, ...] | None = None  # e.g. (False, True) = fast inline speculation -> deep thinking escalation
    # Thinking token caps; <= 0 sends no thinking_budget and applies no client cutoff. Off by default so
    # teacher reasoning is never cut. A reply whose reasoning a set budget ended is never admitted.
    thinking_budget_tokens: int = 0  # Turn-1 cap
    escalation_thinking_budget_tokens: int = 0  # Turn-2+ cap (max with the Turn-1 cap)
    # Per-call wall-clock timeout before failing over; <= 0 disables. Off by default: a full reasoning
    # trace can take minutes, and stalled streams are already cut by min_tok_per_s.
    max_stream_seconds: float = 0.0
    min_tok_per_s: float = 12.0  # Abort stalled streams below floor after 10s grace
    fast_tier_models: tuple[str, ...] = ()  # Prioritized on Turn 1
    heavy_tier_models: tuple[str, ...] = ()  # Escalated to on Turn >= 2
    compaction_models: tuple[str, ...] = ()  # Dedicated fast non-thinking tier for CoT summarization (bypasses solver quarantine)
    parallel_turn1_samples: int = 1  # > 1 runs Best-of-K verifier-coupled parallel streams on Turn 1 & cancels siblings on 1st pass
    hedge_after_s: float = 0.0  # > 0 races a hedged stream on fastest model when straggler exceeds threshold
    deadline_seconds: float = 0.0  # > 0 triggers graceful drain & clean receipt before wall-clock cutoff
    max_total_tokens: int = 0  # > 0 triggers graceful drain when cumulative token budget is reached
    # > 0 lets the harvester lower thinking_budget_tokens by itself. While less than this share of the generated tokens
    # is kept, each finished item cuts the budget by 20%, but not below 384 or what the longest admitted reply needed.
    # Off by default: a solution that needs more than the ones before it is then cut and rejected.
    min_token_yield_floor: float = 0.0
    live_status_path: Path | None = None  # Atomic real-time flight-recorder JSON
    control_path: Path | None = None  # Hot-reloadable runtime operator control JSON


def _read_action(value: Any) -> str:
    action = str(value).lower().strip()
    if action not in ("", "run", "pause", "drain", "stop", "cancel_stragglers"):
        raise ValueError(action)
    return action


def _read_names(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError("not a list")
    return tuple(map(str, value))


_CONTROL_READERS: dict[str, Callable[[Any], Any]] = {
    "action": _read_action,
    "max_concurrency": int,
    "thinking_budget_tokens": int,
    "hedge_after_s": float,
    "max_stream_seconds": float,
    "disabled_models": _read_names,
    "rpm_limit": int,
    "tpm_limit": int,
    "straggler_cutoff_s": float,
}


@dataclass(frozen=True)
class HarvestRuntimeControl:
    """The keys of the hot-reloadable `control.json` of a live harvest. A setting that is missing or null stays as it is."""

    action: str = "run"  # "run" | "pause" | "drain" | "stop" | "cancel_stragglers"
    max_concurrency: int | None = None
    thinking_budget_tokens: int | None = None
    hedge_after_s: float | None = None
    max_stream_seconds: float | None = None
    disabled_models: tuple[str, ...] | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    straggler_cutoff_s: float = 15.0

    @classmethod
    def read(cls, document: bytes) -> tuple[HarvestRuntimeControl, list[str]]:
        """The settings in a control file, and what in it cannot be used. ValueError when it holds no JSON object.

        A file without an action means "run". A file with a mistake may have meant something else, so without a valid
        action it has none (""), and a paused harvest stays paused.
        """
        try:
            keys = json.loads(document)
        except ValueError as exc:
            raise ValueError(f"the file is not JSON: {exc}") from exc
        if not isinstance(keys, dict):
            raise ValueError("the file does not hold a JSON object")
        settings: dict[str, Any] = {}
        unusable: list[str] = []
        for key, value in keys.items():
            if key not in _CONTROL_READERS:
                unusable.append(f"unknown key {key!r}")
            elif value is not None:
                try:
                    settings[key] = _CONTROL_READERS[key](value)
                except (TypeError, ValueError, OverflowError):
                    unusable.append(f"{key}={value!r}")
        if unusable or keys.get("action", "run") is None:
            settings.setdefault("action", "")
        return cls(**settings), unusable


@dataclass(frozen=True)
class HarvestItemSpec:
    task_id: str
    task_type: str
    system_prompt: str
    user_prompt: str
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HarvestedTrace:
    task_id: str
    task_type: str
    prompt: str
    response: str
    verified: bool
    solved_at_turn: int | None  # 1..K, or None if unsolved / oracle-guided
    provenance: str
    teacher_model: str = ""
    cot_compacted: bool = False
    cot_word_count: int = 0
    api_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_ms: float = 0.0
    # The rejected reply of each failed turn in order, then of the guided call, then what the verifier, the diagnostic,
    # the hint function or the compaction raised, such as "turn_1_verifier_error:TimeoutError: ...".
    failed_attempts: tuple[str, ...] = ()
    length_cutoffs: int = 0  # teacher calls cut by max_tokens or by the thinking budget (rejected)
    thinking_budgets: tuple[int | None, ...] = ()  # the budget each turn was asked with; None sends none
    solve_settings: str = ""  # digest of the prompt settings, models and caps the teacher was asked with


@dataclass(frozen=True)
class HarvestTelemetryReceipt:
    total_items: int
    verified_admitted: int
    rejected_unsolved: int
    admission_rate: float
    pass_by_turn: Mapping[str, int]
    provenance_breakdown: Mapping[str, int]
    models_used_breakdown: Mapping[str, int]
    cot_compacted_count: int
    mean_cot_words: float
    total_api_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    p50_call_latency_ms: float
    p95_call_latency_ms: float
    wall_clock_seconds: float
    verified_traces_per_second: float
    # Pace-vs-ceiling & control-plane audit fields:
    deferred_by_deadline_or_budget: int = 0
    stopped_reason: str = "completed"
    kept_output_tokens_est: int = 0
    token_yield_ratio: float = 1.0
    hedged_calls_launched: int = 0
    hedged_wins: int = 0
    thinking_budget_cutoffs: int = 0
    effective_thinking_budget_final: int = 0
    estimated_ceiling_traces_per_second: float = 0.0
    pace_fraction_of_ceiling: float = 0.0
    worker_utilization: float = 0.0
    per_model_telemetry: Mapping[str, Any] = field(default_factory=dict)
    control_events_applied: tuple[str, ...] = ()
    length_cutoffs: int = 0  # teacher calls cut by max_tokens or the thinking budget; never admitted
    items_with_length_cutoff: int = 0
    call_failed: int = 0  # items without a verdict because a teacher call or their worker failed; the next run retries them
    effective_caps: Mapping[str, Any] = field(default_factory=dict)
    # The counts, the token totals and their yield are those of every trace in the result, cached ones included. The
    # latencies, the traces per second, the ceiling and the pace are those of this call of harvest(), and so are these three:
    session_items: int = 0  # items that got their result in this call
    cached_items: int = 0  # items that the cache answered
    session_api_calls: int = 0  # teacher calls, compactions of cached traces included
    # A call that was cut, by a hedge that won, a timeout or a stop, counts once the server has it. Its tokens are the
    # prompt and the text so far, at four characters each.
    # Items whose "verifier", "diagnostic", "hint" or "compaction" raised. failed_attempts has the reason.
    step_errors: Mapping[str, int] = field(default_factory=dict)


def _cot_word_count(text: str) -> int:
    m = _THINK_BLOCK_RE.search(text)
    if not m:
        return 0
    return len(m.group(1).split())


def _wrap_tagless_derivation_in_think(cand: str, fallback_tail: str = "") -> str:
    """Recover `<think>...</think>` when a model's `enable_thinking=False` template suppresses `<think>` tags."""
    s = cand.strip()
    if "<think>" in s.lower() and "</think>" in s.lower():
        return s
    clean = re.sub(r"</?think>", "", s, flags=re.IGNORECASE).strip()

    split_pos = -1
    if fallback_tail and fallback_tail in clean:
        split_pos = clean.find(fallback_tail)
    else:
        low = clean.lower()
        positions = [low.find(mk.lower()) for mk in _ANSWER_TAG_MARKERS if low.find(mk.lower()) != -1]
        json_m = re.search(r"\n(\{[^{}]*\})\s*$", clean, flags=re.DOTALL)
        if json_m is not None:
            positions.append(json_m.start(1))
        if positions:
            split_pos = min(positions)

    if split_pos > 0:
        deriv = clean[:split_pos].strip()
        tail = clean[split_pos:].strip()
        if deriv:
            return f"<think>\n{deriv}\n</think>\n\n{tail}"
    elif fallback_tail and clean:
        return f"<think>\n{clean}\n</think>\n\n{fallback_tail}"
    return s


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return round(float(sorted_vals[idx]), 2)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", errors="backslashreplace")
    os.replace(tmp_p, path)


def _read_cache(path: Path) -> list[HarvestedTrace]:
    """The traces of a harvest cache, one JSON object per line feed. A teacher's text may hold a U+2028, so not splitlines().

    A killed run can leave half a trace at the end. It is moved out, so that the next trace starts on a line of its own.
    """
    data = path.read_bytes()
    while data and not data.endswith(b"\n"):  # half a trace, or one that another run is writing now
        time.sleep(0.2)
        before, data = data, path.read_bytes()
        if data == before:
            break
    *lines, last = data.split(b"\n")
    if last.strip():
        try:
            json.loads(last)
        except ValueError:
            half = path.with_name(path.name + ".half")
            _append_line(half, last + b"\n")
            if path.stat().st_size != len(data):  # it was written to after all
                return _read_cache(path)
            os.truncate(path, len(data) - len(last))
            warnings.warn(f"{path}: the last line is half a trace. It is now in {half.name}, and its item is asked again", stacklevel=3)
        else:
            lines.append(last)
            _append_line(path, b"\n")
    traces: list[HarvestedTrace] = []
    for line in lines:
        if line.strip():
            d = json.loads(line)
            for name in ("failed_attempts", "thinking_budgets"):
                d[name] = tuple(d.get(name, ()))
            traces.append(HarvestedTrace(**d))
    return traces


def _append_line(path: Path, line: bytes) -> None:
    """Write a line to the end of a file and to the disk. A full disk leaves no half of it, which would spoil the next one."""
    with path.open("ab", buffering=0) as f:
        start = f.tell()
        try:
            while line:
                line = line[f.write(line) :]
        except OSError:
            f.truncate(start)
            raise
        os.fsync(f.fileno())


def _unwind(signum: int, frame: Any) -> None:
    signal.signal(signum, signal.SIG_DFL)
    raise SystemExit(128 + signum)


def _default_ending_signals() -> None:
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) is _unwind:
            signal.signal(getattr(signal, name), signal.SIG_DFL)


# A process that a verifier forks dies of these signals, as it would without the handler. A handler would have to wait for
# the next line of Python, which a loop in C never reaches.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_default_ending_signals)


@contextlib.contextmanager
def _ending_signals_raise() -> Iterator[None]:
    """Make SIGTERM and SIGHUP end the block with an exception, as Ctrl-C does. A second one ends the process at once.

    Only where the default action would kill it: nohup ignores SIGHUP, and a caller may have its own handler.
    """
    if threading.current_thread() is threading.main_thread():  # no other thread may set a handler
        for name in ("SIGTERM", "SIGHUP"):
            if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) == signal.SIG_DFL:
                signal.signal(getattr(signal, name), _unwind)
    try:
        yield
    finally:
        if threading.current_thread() is threading.main_thread():
            _default_ending_signals()


@dataclass
class _InFlightSlot:
    task_id: str
    turn: int
    started_at: float
    cancel_event: threading.Event
    model: str = "dispatching"
    streamed_tokens: int = 0
    hedged: bool = False
    leave: threading.Event = field(default_factory=threading.Event)  # do not even wait for an answer that cannot be cut


@dataclass
class _Call:
    """One request. Its tokens are an estimate until the reply is back with its usage."""

    prompt_tokens: int
    completion_tokens: int = 0
    latency_ms: float | None = None  # None until the reply is back
    given_up: bool = False  # it was out when the harvest went on without it


@dataclass
class _Cost:
    """Of the calls that came back, and of the ones that were cut after the server had got them."""

    api_calls: int
    prompt_tokens: int
    completion_tokens: int
    latencies_ms: list[float]  # one per call that came back


@dataclass
class _ItemLog:
    """What one item has cost and tried so far. Kept outside its steps, so that an item that ends early still reports it."""

    turns: list[tuple[bool, int | None, tuple[str, ...]]] = field(default_factory=list)  # settings of each turn
    attempts: list[str] = field(default_factory=list)  # one per failed turn, then the guided call
    step_errors: list[str] = field(default_factory=list)
    calls: list[_Call] = field(default_factory=list)
    length_cutoffs: int = 0
    solution_tokens: int = 0  # reasoning, at most, of the reply that solved the item
    leave: threading.Event = field(default_factory=threading.Event)  # that of its slot
    # Hedged and parallel calls come back in threads of their own.
    lock: threading.Lock = field(default_factory=threading.Lock)

    def sent(self, prompt_tokens: int) -> _Call:
        call = _Call(prompt_tokens)
        with self.lock:
            self.calls.append(call)
        return call

    def came_back(self, call: _Call, res: ChatCompletionResult) -> None:
        with self.lock:
            call.prompt_tokens, call.completion_tokens = res.prompt_tokens, res.completion_tokens
            call.latency_ms = res.latency_ms

    def cost(self) -> _Cost:
        with self.lock:
            counted = [c for c in self.calls if c.latency_ms is not None or c.completion_tokens or c.given_up]
            return _Cost(
                api_calls=len(counted),
                prompt_tokens=sum(c.prompt_tokens for c in counted),
                completion_tokens=sum(c.completion_tokens for c in counted),
                latencies_ms=[c.latency_ms for c in counted if c.latency_ms is not None],
            )

    def step_error(self, step: str, exc: Exception) -> None:
        self.step_errors.append(f"{step}_error:{type(exc).__name__}: {exc}")

    def trace(
        self,
        item: HarvestItemSpec,
        provenance: str,
        response: str = "",
        *,
        verified: bool = False,
        solved_at_turn: int | None = None,
        **more: Any,
    ) -> HarvestedTrace:
        cost = self.cost()
        return HarvestedTrace(
            task_id=item.task_id,
            task_type=item.task_type,
            prompt=item.user_prompt,
            response=response,
            verified=verified,
            solved_at_turn=solved_at_turn,
            provenance=provenance,
            cot_word_count=_cot_word_count(response),
            api_calls=cost.api_calls,
            prompt_tokens=cost.prompt_tokens,
            completion_tokens=cost.completion_tokens,
            total_latency_ms=round(sum(cost.latencies_ms), 2),
            failed_attempts=(*self.attempts, *self.step_errors),
            length_cutoffs=self.length_cutoffs,
            thinking_budgets=tuple(budget for _, budget, _ in self.turns),
            **more,
        )


@dataclass
class _HarvestRun:
    """The state of one call of harvest()."""

    t0: float
    total_items: int
    traces: dict[str, HarvestedTrace] = field(default_factory=dict)  # by task_id: the cached ones, then the new ones too
    new: dict[str, HarvestedTrace] = field(default_factory=dict)  # the ones of this call
    cut: dict[str, HarvestedTrace] = field(default_factory=dict)  # items that were stopped, with what they had cost
    pending: int = 0  # items that the cache does not answer
    api_calls: int = 0
    latencies_ms: list[float] = field(default_factory=list)  # one per call that came back
    lock: threading.Lock = field(default_factory=threading.Lock)


class _LiveCall(concurrent.futures.Future[ChatCompletionResult]):
    """The answer of a call that runs in a daemon thread, which a harvest that ends can leave behind.

    A client looks at `cut` when its server sends something. A server that stays silent, or a client that never looks,
    would hold up the end of the harvest, so the call is given up _CUT_GRACE_S after it was cut. An answer that comes in
    one piece cannot be cut, and it is paid for. Such a call has events in `leave`, and is waited for until one is set.
    """

    def __init__(
        self,
        call: Callable[[], ChatCompletionResult],
        cut: threading.Event,
        leave: Sequence[threading.Event],
        count: Callable[[], None],
    ) -> None:
        super().__init__()
        self.cut, self.count = cut, count
        self._ends_wait = leave or (cut,)
        self._give_up_at: float | None = None
        threading.Thread(target=self._run, args=(call,), daemon=True).start()

    def _run(self, call: Callable[[], ChatCompletionResult]) -> None:
        answer: ChatCompletionResult | None = None
        error: BaseException | None = None
        try:
            answer = call()
        except BaseException as exc:
            error = exc
        with contextlib.suppress(concurrent.futures.InvalidStateError):  # given up already
            self.set_exception(error) if error is not None else self.set_result(answer)

    def give_up(self) -> None:
        """Go on without the answer. The call counts with its prompt and what it has streamed."""
        self.count()
        with contextlib.suppress(concurrent.futures.InvalidStateError):  # the answer is back after all
            self.set_exception(InterruptedError("harvest_call_cut_without_an_answer"))

    @staticmethod
    def first_back(calls: Iterable[_LiveCall], timeout: float) -> tuple[set[_LiveCall], set[_LiveCall]]:
        """The calls that are done and the others, once one is done or after `timeout` seconds."""
        done, out = concurrent.futures.wait(calls, timeout, concurrent.futures.FIRST_COMPLETED)
        for call in out:
            if call.cut.is_set() and any(event.is_set() for event in call._ends_wait):
                call._give_up_at = call._give_up_at or time.monotonic() + _CUT_GRACE_S
                if time.monotonic() >= call._give_up_at:
                    call.give_up()
        return done, out

    def answer(self) -> ChatCompletionResult:
        while not self.done():
            self.first_back([self], timeout=0.2)
        return self.result()

    @staticmethod
    def drop(calls: Sequence[_LiveCall]) -> None:
        """End a race. A call that is still out a moment after it was cut was sent, so it is paid for."""
        for call in calls:
            call.cut.set()
        for call in concurrent.futures.wait(calls, timeout=0.05).not_done:
            call.give_up()


class VerifiedDistillHarvester:
    """Controllable multi-turn distillation harvester with tiered routing, hedging, thinking budgets, and live control plane."""

    def __init__(
        self,
        client: ChatCompletionClient,
        verifier_fn: Callable[[HarvestItemSpec, str], tuple[bool, Mapping[str, Any]]],
        diagnostic_fn: Callable[[HarvestItemSpec, str, Mapping[str, Any]], str],
        policy: HarvestPolicyConfig = HarvestPolicyConfig(),
        oracle_hint_fn: Callable[[HarvestItemSpec], str | None] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        if policy.fallback_policy not in ("strict_teacher_only", "oracle_guided_teacher"):
            raise ValueError(f"Unsupported fallback_policy: {policy.fallback_policy}")
        served = getattr(client, "model_cascade", ())
        for tier in ("fast_tier_models", "heavy_tier_models"):
            unknown = [m for m in getattr(policy, tier) if m not in served]
            if served and unknown:
                warnings.warn(f"{tier}: the client serves {list(served)}, so no call goes to {unknown}", stacklevel=2)
        self.client = client
        self.verifier_fn = verifier_fn
        self.diagnostic_fn = diagnostic_fn
        self.policy = policy
        self.oracle_hint_fn = oracle_hint_fn
        self.progress_callback = progress_callback
        parameters = inspect.signature(self.client.complete).parameters
        self._client_accepts_extended = "cancel_event" in parameters
        self._client_reports = "progress_hook" in parameters

        # Dynamic runtime state mutated safely by control.json or yield governor
        self._rt_lock = threading.Lock()
        self._poll_lock = threading.Lock()
        self._active_concurrency_cap = max(1, policy.max_concurrency)
        self._effective_thinking_budget = policy.thinking_budget_tokens
        self._control_thinking_budget: int | None = None  # from the control file; the next run starts with it
        self._effective_hedge_after_s = policy.hedge_after_s
        self._effective_max_stream_s = policy.max_stream_seconds
        self._paused = False
        self._drain_event = threading.Event()
        self._stop_now_event = threading.Event()
        self._leave_event = threading.Event()  # do not even wait for the answers that cannot be cut
        self._stopped_reason = "completed"
        self._control_events: list[str] = []
        self._last_control_mtime: float = -1.0
        self._last_control_raw: bytes = b""

        self._in_flight: dict[str, _InFlightSlot] = {}
        self._hedged_launched = 0
        self._hedged_wins = 0
        self._busy_worker_integral_s = 0.0
        self._last_integral_ts = 0.0
        self._cum_tokens = 0
        self._cum_kept_tokens = 0
        self._cum_comp_tokens_new = 0
        self._new_admitted_cnt = 0
        self._longest_solution = 0

    def _update_busy_integral_locked(self, now: float) -> None:
        if self._last_integral_ts > 0.0:
            dt = max(0.0, now - self._last_integral_ts)
            self._busy_worker_integral_s += dt * len(self._in_flight)
        self._last_integral_ts = now

    def _acquire_concurrency_slot(self, task_id: str) -> _InFlightSlot | None:
        """Gate task start on dynamic max_concurrency, pause state, deadline, and token budget.

        Returns None when the harvest ends before the task may start.
        """
        while True:
            if self._stop_now_event.is_set() or self._drain_event.is_set():
                return None
            with self._rt_lock:
                if not self._paused and len(self._in_flight) < self._active_concurrency_cap:
                    now = time.perf_counter()
                    self._update_busy_integral_locked(now)
                    slot = _InFlightSlot(task_id=task_id, turn=1, started_at=now, cancel_event=threading.Event())
                    self._in_flight[task_id] = slot
                    return slot
            time.sleep(0.03)

    def _release_concurrency_slot(self, task_id: str) -> None:
        with self._rt_lock:
            self._update_busy_integral_locked(time.perf_counter())
            self._in_flight.pop(task_id, None)

    def _stop_now_locked(self, reason: str) -> None:
        """Start nothing new and cut the calls in flight. The caller holds _rt_lock."""
        self._stopped_reason = reason
        self._drain_event.set()
        self._stop_now_event.set()
        for sl in self._in_flight.values():
            sl.cancel_event.set()

    def _poll_control_and_budgets(self, t0: float) -> None:
        with self._poll_lock:  # the heartbeat and the main loop both poll, and an event counts once
            elapsed = time.perf_counter() - t0
            if (
                self.policy.deadline_seconds > 0.0
                and elapsed >= self.policy.deadline_seconds
                and not self._drain_event.is_set()
            ):
                with self._rt_lock:
                    self._control_events.append(f"deadline_reached({elapsed:.1f}s)")
                    self._stop_now_locked("deadline")

            with self._rt_lock:
                cur_toks = self._cum_tokens
            if (
                self.policy.max_total_tokens > 0
                and cur_toks >= self.policy.max_total_tokens
                and not self._drain_event.is_set()
            ):
                with self._rt_lock:
                    self._stopped_reason = "token_budget"
                    self._control_events.append(f"token_budget_reached({cur_toks}>={self.policy.max_total_tokens})")
                    self._drain_event.set()

            c_path = self.policy.control_path
            if c_path is None:
                return
            try:
                mtime = c_path.stat().st_mtime
                if mtime == self._last_control_mtime:
                    return
                document = c_path.read_bytes().strip()
            except OSError:  # not there, or just being replaced
                return
            self._last_control_mtime = mtime
            if document and document != self._last_control_raw:
                self._last_control_raw = document
                self._apply_control(document, t0)

    def _apply_control(self, document: bytes, t0: float) -> None:
        """Apply a changed control file. What cannot be used goes to the event log, and the harvest goes on."""
        now = time.perf_counter()
        try:
            ctl, unusable = HarvestRuntimeControl.read(document)
        except ValueError as exc:
            with self._rt_lock:
                self._control_events.append(f"t={now - t0:.1f}s:control_file_ignored({exc})")
            return
        applied: list[str] = []
        with self._rt_lock:
            if ctl.max_concurrency is not None:
                self._active_concurrency_cap = max(1, ctl.max_concurrency)
                applied.append(f"max_concurrency={self._active_concurrency_cap}")
            self._control_thinking_budget = ctl.thinking_budget_tokens
            if ctl.thinking_budget_tokens is not None:
                self._effective_thinking_budget = ctl.thinking_budget_tokens
                applied.append(f"thinking_budget_tokens={self._effective_thinking_budget}")
            if ctl.hedge_after_s is not None:
                self._effective_hedge_after_s = ctl.hedge_after_s
                applied.append(f"hedge_after_s={self._effective_hedge_after_s}")
            if ctl.max_stream_seconds is not None:
                self._effective_max_stream_s = ctl.max_stream_seconds
                applied.append(f"max_stream_seconds={self._effective_max_stream_s}")

            if ctl.action == "pause":
                self._paused = True
                applied.append("action=pause")
            elif ctl.action == "run":
                if self._paused:
                    applied.append("action=run")
                self._paused = False
            elif ctl.action == "cancel_stragglers":
                stragglers = [sl for sl in self._in_flight.values() if now - sl.started_at >= ctl.straggler_cutoff_s]
                for sl in stragglers:
                    sl.cancel_event.set()
                    sl.leave.set()
                applied.append(f"action=cancel_stragglers(n={len(stragglers)})")
            elif ctl.action == "drain":
                self._stopped_reason = "control_drain"
                self._drain_event.set()
                self._paused = False
                applied.append("action=drain")
            elif ctl.action == "stop":
                self._stop_now_locked("control_stop")
                self._paused = False
                applied.append("action=stop")

        if ctl.disabled_models is not None:
            if hasattr(self.client, "set_disabled_models"):
                self.client.set_disabled_models(ctl.disabled_models)  # type: ignore[attr-defined]
                applied.append(f"disabled_models={list(ctl.disabled_models)}")
            else:
                unusable.append("disabled_models: this client cannot disable a model")
        gov = getattr(self.client, "governor", None)
        for name, limit in (("rpm_limit", ctl.rpm_limit), ("tpm_limit", ctl.tpm_limit)):
            if limit is None:
                continue
            if isinstance(gov, TokenBucketGovernor):
                gov.update_limits(**{name: limit})
                applied.append(f"{name}={limit}")
            else:
                unusable.append(f"{name}: this client has no rate governor")

        with self._rt_lock:
            if applied:
                self._control_events.append(f"t={now - t0:.1f}s:" + ",".join(applied))
            if unusable:
                self._control_events.append(f"t={now - t0:.1f}s:control_keys_ignored({'; '.join(unusable)})")

    def _start_call(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        enable_thinking: bool,
        thinking_budget: int | None,
        preferred_models: Sequence[str] | None,
        exclude_models: Sequence[str] | None,
        cancel_event: threading.Event,
        log: _ItemLog,
        slot_task_id: str | None = None,
        ignore_disabled_for_preferred: bool = False,
    ) -> _LiveCall:
        prompt_tokens = sum(len(m.get("content", "")) for m in messages) // 4
        top_logprobs = self.policy.top_logprobs if not enable_thinking else None
        # One per request that the client makes: after a failure it tries again, or the next model. A client that does not
        # say when it sends one is taken to send it at once.
        sent: list[_Call] = [] if self._client_reports else [log.sent(prompt_tokens)]

        def _hook(m_used: str, stream_toks: int) -> None:
            if not sent or not stream_toks:
                sent.append(log.sent(prompt_tokens))
            sent[-1].completion_tokens = stream_toks
            if slot_task_id is None:
                return
            with self._rt_lock:
                sl = self._in_flight.get(slot_task_id)
                if sl is not None:
                    sl.model = m_used
                    sl.streamed_tokens = stream_toks

        call = functools.partial(
            self.client.complete,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            top_logprobs=top_logprobs,
        )
        if self._client_accepts_extended:
            with self._rt_lock:
                max_s = self._effective_max_stream_s
            call = functools.partial(
                call,
                thinking_budget_tokens=thinking_budget if enable_thinking else None,
                max_stream_seconds=max_s if max_s > 0 else None,
                min_tok_per_s=self.policy.min_tok_per_s,
                cancel_event=cancel_event,
                preferred_models=preferred_models,
                exclude_models=exclude_models,
                ignore_disabled_for_preferred=ignore_disabled_for_preferred,
                progress_hook=_hook,
            )

        def _complete() -> ChatCompletionResult:
            res = call()
            log.came_back(sent[-1] if sent else log.sent(prompt_tokens), res)
            return res

        def _count_given_up() -> None:
            if sent:  # else it still waited for the rate governor
                sent[-1].given_up = True

        streams = self._client_accepts_extended and getattr(self.client, "use_streaming", True) and not top_logprobs
        return _LiveCall(_complete, cancel_event, () if streams else (self._leave_event, log.leave), _count_given_up)

    def _call_client_once(self, messages: Sequence[Mapping[str, str]], **settings: Any) -> ChatCompletionResult:
        return self._start_call(messages, **settings).answer()

    def _complete_with_optional_hedge(
        self,
        item_id: str,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        enable_thinking: bool,
        thinking_budget: int | None,
        preferred_models: Sequence[str] | None,
        slot_cancel: threading.Event,
        log: _ItemLog,
        accept_fn: Callable[[ChatCompletionResult], bool] | None = None,
        parallel_samples: int = 1,
    ) -> ChatCompletionResult:
        with self._rt_lock:
            hedge_s = self._effective_hedge_after_s

        if self._client_accepts_extended and parallel_samples > 1:
            # Best-of-K parallel speculation: launch K streams simultaneously; first VERIFIED pass cancels siblings!
            k = min(4, int(parallel_samples))
            cancels = [threading.Event() for _ in range(k)]
            futs: dict[_LiveCall, int] = {}
            try:
                for idx in range(k):
                    t_k = temperature if idx == 0 else min(0.55, max(0.20, temperature + 0.22 * idx))
                    # Diversify across preferred_models if >= 2 models exist
                    p_mods = (
                        (preferred_models[idx % len(preferred_models)],) + tuple(preferred_models)
                        if (preferred_models and len(preferred_models) > 1)
                        else preferred_models
                    )
                    f = self._start_call(
                        messages,
                        temperature=t_k,
                        max_tokens=max_tokens,
                        enable_thinking=enable_thinking,
                        thinking_budget=thinking_budget,
                        preferred_models=p_mods,
                        exclude_models=None,
                        cancel_event=cancels[idx],
                        log=log,
                        slot_task_id=item_id if idx == 0 else None,
                    )
                    futs[f] = idx
                with self._rt_lock:
                    self._hedged_launched += k - 1

                active_k = set(futs.keys())
                fallback_k: ChatCompletionResult | None = None
                last_exc_k: BaseException | None = None
                while active_k:
                    if slot_cancel.is_set() or self._stop_now_event.is_set():
                        for ev in cancels:
                            ev.set()
                    done_k, active_k = _LiveCall.first_back(active_k, timeout=0.20)
                    for f in done_k:
                        try:
                            res_k = f.result()
                            ok_k = True if accept_fn is None else bool(accept_fn(res_k))
                            if ok_k or (not active_k and fallback_k is None):
                                if ok_k:
                                    for other_i, ev in enumerate(cancels):
                                        if other_i != futs[f]:
                                            ev.set()
                                    if futs[f] > 0:
                                        with self._rt_lock:
                                            self._hedged_wins += 1
                                return res_k
                            fallback_k = res_k
                        except BaseException as exc:
                            last_exc_k = exc
                if fallback_k is not None:
                    return fallback_k
                assert last_exc_k is not None
                raise last_exc_k
            finally:
                _LiveCall.drop(list(futs))

        if not self._client_accepts_extended or hedge_s <= 0.0:
            return self._call_client_once(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                thinking_budget=thinking_budget,
                preferred_models=preferred_models,
                exclude_models=None,
                cancel_event=slot_cancel,
                log=log,
                slot_task_id=item_id,
            )

        pri_cancel = threading.Event()
        hdg_cancel = threading.Event()

        def _link_parent_cancel() -> bool:
            if slot_cancel.is_set() or self._stop_now_event.is_set():
                pri_cancel.set()
                hdg_cancel.set()
                return True
            return False

        race: list[_LiveCall] = []
        try:
            f_pri = self._start_call(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                thinking_budget=thinking_budget,
                preferred_models=preferred_models,
                exclude_models=None,
                cancel_event=pri_cancel,
                log=log,
                slot_task_id=item_id,
            )
            race.append(f_pri)
            deadline_h = time.perf_counter() + hedge_s
            while time.perf_counter() < deadline_h:
                if _link_parent_cancel():
                    break
                done, _ = concurrent.futures.wait([f_pri], timeout=min(0.15, max(0.01, deadline_h - time.perf_counter())))
                if done:
                    return f_pri.result()

            if _link_parent_cancel() or self._drain_event.is_set():
                while not f_pri.done():  # a stop can follow the drain
                    _link_parent_cancel()
                    _LiveCall.first_back(race, timeout=0.20)
            if f_pri.done():
                return f_pri.result()

            # Primary straggled past hedge_after_s -> fire 1 hedged request excluding the slow model!
            slow_model = ""
            with self._rt_lock:
                sl = self._in_flight.get(item_id)
                if sl is not None:
                    sl.hedged = True
                    if sl.model != "dispatching":
                        slow_model = sl.model
                self._hedged_launched += 1

            excl = (slow_model,) if slow_model else None
            hedge_pref = self.policy.fast_tier_models or preferred_models
            f_hdg = self._start_call(
                messages,
                temperature=min(0.4, temperature + 0.1),
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                thinking_budget=thinking_budget,
                preferred_models=hedge_pref,
                exclude_models=excl,
                cancel_event=hdg_cancel,
                log=log,
                slot_task_id=None,
            )
            race.append(f_hdg)

            active = set(race)
            last_exc: BaseException | None = None
            fallback_unverified: ChatCompletionResult | None = None
            while active:
                _link_parent_cancel()
                done, active = _LiveCall.first_back(active, timeout=0.20)
                for f in done:
                    try:
                        cand_res = f.result()
                        # Verifier-coupled hedging: only cancel the other in-flight stream if this result VERIFIES!
                        is_verified_win = True if accept_fn is None else bool(accept_fn(cand_res))
                        if is_verified_win or (not active and fallback_unverified is None):
                            if f is f_hdg and is_verified_win:
                                pri_cancel.set()
                                with self._rt_lock:
                                    self._hedged_wins += 1
                            elif f is f_pri and is_verified_win:
                                hdg_cancel.set()
                            return cand_res
                        fallback_unverified = cand_res
                    except BaseException as exc:
                        last_exc = exc
            if fallback_unverified is not None:
                return fallback_unverified
            assert last_exc is not None
            raise last_exc
        finally:
            _LiveCall.drop(race)

    def _maybe_compact_verified_cot(
        self,
        item: HarvestItemSpec,
        verified_resp: str,
        cancel_ev: threading.Event,
        log: _ItemLog,
    ) -> tuple[str, bool]:
        """Compress sprawling frontier <think> scratchpads into linear student-sized derivations & re-verify.

        Returns the text to keep and whether it is the compacted one. The verified answer is paid for, so it stays as it
        is when the compaction fails, is rejected, or the harvest stops.
        """
        words = _cot_word_count(verified_resp)
        if self.policy.cot_max_words <= 0 or words <= self.policy.cot_max_words:
            return verified_resp, False
        if cancel_ev.is_set() or self._stop_now_event.is_set():
            return verified_resp, False

        m_think = _THINK_BLOCK_RE.search(verified_resp)
        assert m_think is not None
        final_tail = verified_resp[m_think.end() :].strip()
        raw_think_body = m_think.group(1).strip()
        if len(raw_think_body) > 4200:
            excerpt = raw_think_body[:1600] + "\n...[intermediate scratchpad omitted]...\n" + raw_think_body[-2400:]
            compact_src = f"<think>\n{excerpt}\n</think>\n\n{final_tail}"
        else:
            compact_src = verified_resp

        compact_msgs = [
            {
                "role": "system",
                "content": (
                    "You are compacting a verified reasoning trace for a compact student model. "
                    f"Write a direct, linear, dead-end-free step-by-step derivation inside <think>...</think> "
                    f"of at most {self.policy.cot_max_words} words, then reproduce "
                    "the exact verified final answer tags verbatim."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Problem:\n{item.user_prompt}\n\n"
                    f"Verified solution to compact (keep final answer `{final_tail}` exact):\n{compact_src}"
                ),
            },
        ]
        comp_pref = self.policy.compaction_models or self.policy.fast_tier_models or None
        try:
            res = self._call_client_once(
                compact_msgs,
                temperature=0.0,
                max_tokens=self.policy.max_compact_tokens,
                enable_thinking=False,
                thinking_budget=None,
                preferred_models=comp_pref,
                exclude_models=None,
                cancel_event=cancel_ev,
                log=log,
                slot_task_id=item.task_id,
                ignore_disabled_for_preferred=bool(self.policy.compaction_models),
            )
            if res.cutoff_reason:
                return verified_resp, False
            cand = _wrap_tagless_derivation_in_think(res.combined_think_response(), fallback_tail=final_tail)
            ok, _ = self.verifier_fn(item, cand)
            if ok and "<think>" in cand.lower() and "</think>" in cand.lower() and _cot_word_count(cand) >= 4:
                return cand, True

            m_c = _THINK_BLOCK_RE.search(cand)
            if m_c is not None and len(m_c.group(1).split()) >= 4:
                spliced = f"<think>\n{m_c.group(1).strip()}\n</think>\n\n{final_tail}"
                ok_sp, _ = self.verifier_fn(item, spliced)
                if ok_sp:
                    return spliced, True
        except InterruptedError:  # cancelled
            pass
        except Exception as exc:
            log.step_error("compaction", exc)
        return verified_resp, False

    def _record_token_accounting_and_yield_governor(self, log: _ItemLog, kept_resp: str | None) -> None:
        """Count what an item cost against the text that is kept of it, if any."""
        floor, cost = self.policy.min_token_yield_floor, log.cost()
        with self._rt_lock:
            self._cum_tokens += cost.prompt_tokens + cost.completion_tokens
            self._cum_comp_tokens_new += cost.completion_tokens
            if kept_resp is not None:
                self._cum_kept_tokens += max(1, len(kept_resp) // 4)
                self._new_admitted_cnt += 1
                self._longest_solution = max(self._longest_solution, log.solution_tokens)
            if floor <= 0.0 or self._new_admitted_cnt < 6 or self._cum_comp_tokens_new <= 0:
                return
            cur_yield = self._cum_kept_tokens / float(self._cum_comp_tokens_new)
            old = self._effective_thinking_budget
            enough = int(self._longest_solution / _BUDGET_REACHED_FRACTION) + 1
            new = max(384, enough, int(old * 0.80))
            if cur_yield < floor and new < old:
                self._effective_thinking_budget = new
                self._control_events.append(
                    f"yield_governor_tightened_budget(yield={cur_yield:.2f}<{floor:.2f},thinking_budget_tokens={old}->{new})"
                )

    def _process_one_managed(self, item: HarvestItemSpec) -> tuple[HarvestedTrace, list[float]] | None:
        """The trace of an item and the latency of each call that came back. None when the harvest ended before it started."""
        slot = self._acquire_concurrency_slot(item.task_id)
        if slot is None:
            return None
        log = _ItemLog(leave=slot.leave)
        try:
            try:
                tr = self._process_one(item, slot.cancel_event, log)
            except InterruptedError:
                tr = log.trace(item, _DEFERRED)
            except Exception as exc:  # no verdict, so the next run asks again
                done = len(log.attempts)
                step = f"turn_{done + 1}" if done < len(self.policy.temperature_ladder) else "guided"
                log.attempts.append(f"{step}_error:{type(exc).__name__}: {exc}")
                tr = log.trace(item, "call_failed")
            self._record_token_accounting_and_yield_governor(log, tr.response if tr.verified else None)
        finally:
            self._release_concurrency_slot(item.task_id)
        return tr, log.cost().latencies_ms

    def _process_one(self, item: HarvestItemSpec, cancel_ev: threading.Event, log: _ItemLog) -> HarvestedTrace:
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": item.system_prompt},
            {"role": "user", "content": item.user_prompt},
        ]

        for turn_idx, temp in enumerate(self.policy.temperature_ladder, start=1):
            if cancel_ev.is_set() or self._stop_now_event.is_set():
                raise InterruptedError("cancelled_before_turn")
            with self._rt_lock:
                sl = self._in_flight.get(item.task_id)
                if sl is not None:
                    sl.turn = turn_idx

            # The control file and the yield governor can change the settings while the item runs.
            log.turns.append(self._turn_settings(turn_idx))
            turn_enable_thinking, turn_budget, _ = log.turns[-1]
            pref_models = (
                self.policy.fast_tier_models
                if turn_idx == 1 and self.policy.fast_tier_models
                else (self.policy.heavy_tier_models if turn_idx > 1 and self.policy.heavy_tier_models else None)
            )

            def _verify_candidate(cand_r: ChatCompletionResult) -> bool:
                if cand_r.cutoff_reason:
                    return False
                return self._judge(item, _wrap_tagless_derivation_in_think(cand_r.combined_think_response()))[0]

            try:
                res = self._complete_with_optional_hedge(
                    item.task_id,
                    msgs,
                    temperature=temp,
                    max_tokens=self.policy.max_solve_tokens,
                    enable_thinking=turn_enable_thinking,
                    thinking_budget=turn_budget,
                    preferred_models=pref_models,
                    slot_cancel=cancel_ev,
                    log=log,
                    accept_fn=_verify_candidate,
                    parallel_samples=self.policy.parallel_turn1_samples if turn_idx == 1 else 1,
                )
            except InterruptedError:
                raise
            except ThinkingBudgetExceeded as exc:
                log.length_cutoffs += 1
                log.attempts.append(f"turn_{turn_idx}_thinking_budget_cutoff:{exc}")
                continue
            except Exception as exc:
                log.attempts.append(f"turn_{turn_idx}_error:{exc}")
                continue

            combined = _wrap_tagless_derivation_in_think(res.combined_think_response())
            if res.cutoff_reason:
                # A truncated answer or budget-cut reasoning is never admitted, whatever the verifier says.
                log.length_cutoffs += 1
                ok, v_meta = False, self._cut_details(f"{res.cutoff_reason}_cutoff", turn_budget)
            else:
                ok, v_meta, v_exc = self._judge(item, combined)
                if v_exc is not None:
                    log.step_error(f"turn_{turn_idx}_verifier", v_exc)
            if hasattr(self.client, "record_verify_outcome"):
                self.client.record_verify_outcome(res.model_used, ok)  # type: ignore[attr-defined]

            if ok:
                log.solution_tokens = max(res.completion_tokens, _reasoning_tokens(None, res.reasoning_content))
                final_txt, did_compact = self._maybe_compact_verified_cot(item, combined, cancel_ev, log)
                return log.trace(
                    item,
                    f"teacher_verified_turn_{turn_idx}",
                    final_txt,
                    verified=True,
                    solved_at_turn=turn_idx,
                    teacher_model=res.model_used,
                    cot_compacted=did_compact,
                    solve_settings=self._solve_settings(item, log.turns, None),
                )

            log.attempts.append(f"turn_{turn_idx}_{res.cutoff_reason}_cutoff:{combined}" if res.cutoff_reason else combined)
            if turn_idx < len(self.policy.temperature_ladder):
                try:
                    diag = self.diagnostic_fn(item, combined, v_meta)
                except Exception as exc:  # the next turn asks without it
                    log.step_error(f"turn_{turn_idx}_diagnostic", exc)
                    continue
                short_prev = combined.split("</think>")[-1].strip() if "</think>" in combined else combined[-500:]
                msgs.append({"role": "assistant", "content": short_prev})
                msgs.append({"role": "user", "content": diag})

        try:
            guided = self._guided_request(item)
        except Exception as exc:
            guided = None
            log.step_error("guided_hint", exc)
        if guided is not None:
            if cancel_ev.is_set() or self._stop_now_event.is_set():
                raise InterruptedError("cancelled_before_oracle_fallback")
            guided_msgs, guided_cap = guided
            try:
                res_g = self._call_client_once(
                    guided_msgs,
                    temperature=0.0,
                    max_tokens=guided_cap,
                    enable_thinking=False,
                    thinking_budget=None,
                    preferred_models=self.policy.fast_tier_models or None,
                    exclude_models=None,
                    cancel_event=cancel_ev,
                    log=log,
                    slot_task_id=item.task_id,
                )
            except InterruptedError:
                raise
            except Exception as exc:
                log.attempts.append(f"guided_error:{exc}")
            else:
                comb_g = _wrap_tagless_derivation_in_think(res_g.combined_think_response())
                if res_g.cutoff_reason:
                    log.length_cutoffs += 1
                    log.attempts.append(f"guided_{res_g.cutoff_reason}_cutoff:{comb_g}")
                elif _cot_word_count(comb_g) < 25:
                    log.attempts.append(f"guided_short_derivation:{comb_g}")
                else:
                    ok, _, v_exc = self._judge(item, comb_g)
                    if ok:
                        return log.trace(
                            item,
                            "oracle_guided_teacher_derivation",
                            comb_g,
                            verified=True,
                            teacher_model=res_g.model_used,
                            solve_settings=self._solve_settings(item, log.turns, guided),
                        )
                    log.attempts.append(comb_g)
                    if v_exc is not None:
                        log.step_error("guided_verifier", v_exc)

        return log.trace(
            item,
            "call_failed" if any(map(_CALL_ERROR_RE.match, log.attempts)) else "rejected_unsolved",
            solve_settings=self._solve_settings(item, log.turns, guided),
        )

    def _turn_settings(self, turn_idx: int) -> tuple[bool, int | None, tuple[str, ...]]:
        """Whether a turn that starts now thinks, the thinking budget it sends, and the models that may answer."""
        p = self.policy
        if p.turn_thinking_schedule:
            thinks = bool(p.turn_thinking_schedule[min(turn_idx, len(p.turn_thinking_schedule)) - 1])
        else:
            thinks = p.enable_teacher_thinking
        with self._rt_lock:
            budget = self._effective_thinking_budget
        if turn_idx > 1:
            budget = max(budget, p.escalation_thinking_budget_tokens)
        models = getattr(self.client, "enabled_models", None) or getattr(self.client, "model_cascade", ())
        return thinks, budget if thinks and budget > 0 else None, tuple(models)

    def _guided_request(self, item: HarvestItemSpec) -> tuple[list[dict[str, str]], int] | None:
        """Messages and output cap of the call that follows a failed ladder, or None without a policy or a hint for it."""
        p = self.policy
        if p.fallback_policy != "oracle_guided_teacher" or self.oracle_hint_fn is None:
            return None
        hint = self.oracle_hint_fn(item)
        if not hint:
            return None
        ask = (
            f"{item.user_prompt}\n\n"
            f"[Reference Disassembly / Verification Hint — write the full step-by-step "
            f"<think>...</think> derivation from first principles without mentioning any hint, "
            f"under {max(120, p.cot_max_words)} words, and reproduce the exact verified final tags]:\n{hint}"
        )
        messages = [{"role": "system", "content": item.system_prompt}, {"role": "user", "content": ask}]
        return messages, max(950, p.max_compact_tokens)

    def _solve_settings(
        self,
        item: HarvestItemSpec,
        turns: Sequence[tuple[bool, int | None, tuple[str, ...]]],
        guided: tuple[list[dict[str, str]], int] | None,
    ) -> str:
        """Digest of what a rejection depends on besides the prompt and the verifier."""
        p = self.policy
        settings = (
            item.system_prompt, turns, p.fast_tier_models, p.heavy_tier_models, p.temperature_ladder,
            p.max_solve_tokens, p.parallel_turn1_samples, guided,
        )
        return hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:16]

    def _judge(self, item: HarvestItemSpec, reply: str) -> tuple[bool, Mapping[str, Any], Exception | None]:
        """The verdict on a reply, its details, and what the verifier raised. A verifier that raises rejects the reply."""
        try:
            ok, meta = self.verifier_fn(item, reply)
        except Exception as exc:
            return False, {"reason": f"verifier_exception:{type(exc).__name__}:{exc}"}, exc
        return bool(ok), meta, None

    def _cached_verdict_holds(self, item: HarvestItemSpec, tr: HarvestedTrace) -> bool:
        """Whether a cached trace answers `item` under the current verifier, answer key and solve settings.

        A verifier that raises on a trace it once passed is broken: the error stops the harvest before it pays for
        that answer again. A rejection whose diagnostic raised stands until the diagnostic works.
        """
        if tr.prompt != item.user_prompt:
            return False
        if tr.verified:
            return bool(self.verifier_fn(item, tr.response)[0])
        if self.policy.retry_unsolved_cache or any(map(_CALL_ERROR_RE.match, tr.failed_attempts)):
            return False
        if tr.solve_settings:  # a rejection from before they were stored does not say, and stands
            turns = [self._turn_settings(i) for i, _ in enumerate(self.policy.temperature_ladder, start=1)]
            try:
                guided = self._guided_request(item)
            except Exception:
                if not any(a.startswith("guided_hint_error:") for a in tr.failed_attempts):
                    raise
                guided = None  # as when it raised for this trace
            if tr.solve_settings != self._solve_settings(item, turns, guided):
                return False
        for note in map(_DIAGNOSTIC_ERROR_RE.match, tr.failed_attempts):
            if note and self._diagnostic_works(item, tr, int(note[1]) - 1):
                return False
        return not any(self._judge(item, a)[0] for a in tr.failed_attempts if not _INADMISSIBLE_RE.match(a))

    def _diagnostic_works(self, item: HarvestItemSpec, tr: HarvestedTrace, turn: int) -> bool:
        """Whether the diagnostic function, which raised on a failed turn of a cached trace, has an answer to it now."""
        reply = tr.failed_attempts[turn]
        cut = _CUT_REPLY_RE.match(reply)
        try:
            if cut:
                self.diagnostic_fn(item, reply[cut.end() :], self._cut_details(cut[1], tr.thinking_budgets[turn]))
            else:
                self.diagnostic_fn(item, reply, self._judge(item, reply)[1])
        except Exception:
            return False
        return True

    def _cut_details(self, reason: str, thinking_budget: int | None) -> dict[str, Any]:
        """What the diagnostic function gets on a reply that was cut, which no verifier sees."""
        return {"reason": reason, "max_tokens": self.policy.max_solve_tokens, "thinking_budget": thinking_budget}

    def _recompact_cached_managed(
        self,
        item: HarvestItemSpec,
        tr: HarvestedTrace,
    ) -> tuple[HarvestedTrace, list[float]] | None:
        """A cached trace after one more try to compact it, and the latency of the calls that came back."""
        slot = self._acquire_concurrency_slot(item.task_id)
        if slot is None:
            return None
        log = _ItemLog(leave=slot.leave)
        try:
            text, compacted = self._maybe_compact_verified_cot(item, tr.response, slot.cancel_event, log)
            self._record_token_accounting_and_yield_governor(log, text if compacted else None)
        finally:
            self._release_concurrency_slot(item.task_id)
        cost = log.cost()
        if not cost.api_calls and not log.step_errors:
            return None
        earlier = [a for a in tr.failed_attempts if not a.startswith("compaction_error:")]
        return replace(
            tr,
            response=text,
            cot_compacted=tr.cot_compacted or compacted,
            cot_word_count=_cot_word_count(text),
            api_calls=tr.api_calls + cost.api_calls,
            prompt_tokens=tr.prompt_tokens + cost.prompt_tokens,
            completion_tokens=tr.completion_tokens + cost.completion_tokens,
            total_latency_ms=round(tr.total_latency_ms + sum(cost.latencies_ms), 2),
            failed_attempts=(*earlier, *log.step_errors),
        ), cost.latencies_ms

    def _build_live_status_snapshot(self, run: _HarvestRun, state_label: str) -> dict[str, Any]:
        now = time.perf_counter()
        elapsed = max(1e-4, now - run.t0)
        admitted = [t for t in run.traces.values() if t.verified]
        failed = sum(1 for t in run.traces.values() if t.provenance == "call_failed")
        rejected = len(run.traces) - len(admitted) - failed
        kept_toks = sum(max(1, len(t.response) // 4) for t in admitted)
        paid_for = [*run.traces.values(), *run.cut.values()]
        tot_comp = sum(t.completion_tokens for t in paid_for)
        tot_prompt = sum(t.prompt_tokens for t in paid_for)

        with self._rt_lock:
            self._update_busy_integral_locked(now)
            cap = self._active_concurrency_cap
            cur_budget = self._effective_thinking_budget
            paused = self._paused
            hedged_l = self._hedged_launched
            hedged_w = self._hedged_wins
            util = min(1.0, self._busy_worker_integral_s / max(1e-4, elapsed * cap))
            inflight_list = [
                {
                    "task_id": sl.task_id,
                    "turn": sl.turn,
                    "model": sl.model,
                    "elapsed_s": round(now - sl.started_at, 2),
                    "streamed_tokens": sl.streamed_tokens,
                    "hedged": sl.hedged,
                }
                for sl in sorted(self._in_flight.values(), key=lambda x: x.started_at)
            ]
            ctrl_ev = list(self._control_events)

        capable_tps = (
            self.client.best_capable_tok_per_s()  # type: ignore[attr-defined]
            if hasattr(self.client, "best_capable_tok_per_s")
            else 95.0
        )
        # 3-constraint Roofline physical ceiling (stream concurrency vs 60s sliding-window RPM/TPM governors)
        # of the items the cache did not answer, at what an admitted trace costs in this call, else in the cache:
        n_new = sum(1 for t in run.new.values() if t.verified)
        sample, n_sample = ([*run.new.values(), *run.cut.values()], n_new) if n_new else (paid_for, len(admitted))
        gen_toks = sum(t.completion_tokens for t in sample)
        all_toks = gen_toks + sum(t.prompt_tokens for t in sample)
        calls = sum(t.api_calls for t in sample)
        n_items = max(1, run.pending)
        eff_workers = max(1, min(cap, n_items))
        waves = max(1, (n_items + eff_workers - 1) // eff_workers)
        mean_gen_per_item = (gen_toks / float(n_sample)) if (n_sample and gen_toks > 0) else 600.0
        min_solve_s = max(0.05, mean_gen_per_item / max(1.0, capable_tps))
        stream_min_wall_s = waves * min_solve_s
        min_wall_s = stream_min_wall_s
        bottleneck = "stream_concurrency"

        mean_calls_per_item = (calls / float(n_sample)) if (n_sample and calls > 0) else 1.25
        mean_tot_tok_per_item = (all_toks / float(n_sample)) if (n_sample and all_toks > 0) else 900.0

        gov_obj = getattr(self.client, "governor", None) if hasattr(self.client, "governor") else None
        if isinstance(gov_obj, TokenBucketGovernor):
            if gov_obj.rpm_limit > 0:
                est_tot_calls = n_items * mean_calls_per_item
                rpm_min_wall_s = (max(0.0, est_tot_calls - gov_obj.rpm_limit) / float(gov_obj.rpm_limit)) * 60.0 + min_solve_s
                if rpm_min_wall_s > min_wall_s:
                    min_wall_s = rpm_min_wall_s
                    bottleneck = "rpm_governor"
            if gov_obj.tpm_limit > 0:
                est_tot_toks = n_items * mean_tot_tok_per_item
                tpm_min_wall_s = (max(0.0, est_tot_toks - gov_obj.tpm_limit) / float(gov_obj.tpm_limit)) * 60.0 + min_solve_s
                if tpm_min_wall_s > min_wall_s:
                    min_wall_s = tpm_min_wall_s
                    bottleneck = "tpm_governor"

        est_ceiling = n_items / max(1e-4, min_wall_s)
        cur_pace = n_new / elapsed
        yield_ratio = (kept_toks / float(tot_comp)) if tot_comp > 0 else 1.0

        gov_util = gov_obj.current_utilization() if isinstance(gov_obj, TokenBucketGovernor) else {}
        model_tel = (
            self.client.snapshot_model_telemetry()  # type: ignore[attr-defined]
            if hasattr(self.client, "snapshot_model_telemetry")
            else {}
        )

        return {
            "state": "paused" if paused and state_label == "running" else state_label,
            "elapsed_s": round(elapsed, 2),
            "total_items": run.total_items,
            "completed_in_cache": len(run.traces),
            "verified_admitted": len(admitted),
            "rejected_unsolved": rejected,
            "call_failed": failed,
            "session_items": len(run.new),
            "cached_items": len(run.traces) - len(run.new),
            "session_api_calls": run.api_calls,
            "in_flight_count": len(inflight_list),
            "active_concurrency_limit": cap,
            "effective_thinking_budget_tokens": cur_budget,
            "pace_vs_ceiling": {
                "verified_traces_per_s": round(cur_pace, 3),
                "estimated_ceiling_traces_per_s": round(est_ceiling, 3),
                "pace_fraction_of_ceiling": round(min(1.0, cur_pace / max(1e-4, est_ceiling)), 4),
                "ceiling_bottleneck": bottleneck,
                "worker_utilization": round(util, 4),
                "kept_output_tokens_est": kept_toks,
                "total_completion_tokens": tot_comp,
                "total_prompt_tokens": tot_prompt,
                "token_yield_ratio": round(min(1.0, yield_ratio), 4),
                "hedged_calls_launched": hedged_l,
                "hedged_wins": hedged_w,
            },
            "rate_governor": gov_util,
            "in_flight_tasks": inflight_list,
            "per_model_telemetry": model_tel,
            "control_events_applied": ctrl_ev,
        }

    def harvest(
        self,
        items: Sequence[HarvestItemSpec],
        cache_jsonl: Path | None = None,
    ) -> tuple[list[HarvestedTrace], HarvestTelemetryReceipt]:
        """Run concurrent verified harvest with live telemetry, hot-control plane, hedging, & atomic JSONL resume.

        Each finished trace goes to cache_jsonl at once. Ctrl-C, SIGTERM or an error in the harvester cuts the calls in
        flight, stores what finished and is raised again. The next call with the same cache goes on from there. An answer
        that does not come as a stream cannot be cut, so the harvest waits for it, unless a second Ctrl-C comes.
        """
        run = _HarvestRun(t0=time.perf_counter(), total_items=len(items))
        with self._rt_lock:
            self._last_integral_ts = run.t0
            self._busy_worker_integral_s = 0.0
            self._drain_event.clear()
            self._stop_now_event.clear()
            self._leave_event.clear()
            self._stopped_reason = "completed"
            c_init = self.policy.control_path
            if c_init is not None:
                # A stop or drain from an earlier run does not end this one. The same text, written again, does.
                with contextlib.suppress(OSError, ValueError):
                    mtime = c_init.stat().st_mtime
                    if HarvestRuntimeControl.read(c_init.read_bytes().strip())[0].action in ("stop", "drain"):
                        self._last_control_mtime, self._last_control_raw = mtime, b""

        # The control file may set the thinking budget, which cached rejections are compared under.
        self._poll_control_and_budgets(run.t0)
        spec_by_id = {it.task_id: it for it in items}
        if cache_jsonl is not None and cache_jsonl.exists():
            stored = [(tr, spec_by_id[tr.task_id]) for tr in _read_cache(cache_jsonl) if tr.task_id in spec_by_id]

            def _holds(pair: tuple[HarvestedTrace, HarvestItemSpec]) -> bool:
                tr, item = pair
                try:
                    return self._cached_verdict_holds(item, tr)
                except Exception as exc:
                    raise RuntimeError(
                        f"The verifier or the hint function raised on the cached trace of item {tr.task_id!r} in {cache_jsonl}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

            # A verifier may compile and run code, so it checks as many cached answers at a time as new ones.
            with concurrent.futures.ThreadPoolExecutor(max(1, self.policy.max_concurrency)) as pool:
                verdicts = list(pool.map(_holds, stored))
            for (tr_c, _), holds in zip(stored, verdicts, strict=True):
                known = run.traces.get(tr_c.task_id)
                if holds and (tr_c.verified or known is None or not known.verified):
                    run.traces[tr_c.task_id] = tr_c

        overbudget_to_recompact: list[HarvestItemSpec] = []
        if self.policy.recompact_overbudget_cache and self.policy.cot_max_words > 0:
            max_allowed = int(self.policy.cot_max_words * 1.45)
            for it in items:
                tr_exist = run.traces.get(it.task_id)
                if tr_exist is not None and tr_exist.verified and tr_exist.cot_word_count > max_allowed:
                    overbudget_to_recompact.append(it)

        pending = [it for it in items if it.task_id not in run.traces]
        run.pending = len(pending)
        heartbeat_stop = threading.Event()

        def _store(tr: HarvestedTrace) -> None:
            if cache_jsonl is None:
                return
            # Half of a surrogate pair has no UTF-8. backslashreplace writes it as the escape that JSON has for it.
            line = json.dumps(asdict(tr), ensure_ascii=False).encode("utf-8", "backslashreplace")
            _append_line(cache_jsonl, line + b"\n")

        def _solve(it: HarvestItemSpec) -> bool:
            done = self._process_one_managed(it)
            if done is None:
                return False
            tr, latencies = done
            with run.lock:
                run.api_calls += tr.api_calls
                run.latencies_ms += latencies
                if tr.provenance == _DEFERRED:
                    run.cut[tr.task_id] = tr
                else:
                    _store(tr)
                    run.traces[tr.task_id] = run.new[tr.task_id] = tr
            return True

        def _recompact(it: HarvestItemSpec) -> bool:
            done = self._recompact_cached_managed(it, run.traces[it.task_id])
            if done is None:
                return False
            tr, latencies = done
            with run.lock:
                calls = tr.api_calls - run.traces[tr.task_id].api_calls
                run.api_calls += calls
                run.latencies_ms += latencies
                if calls:
                    _store(tr)
                run.traces[tr.task_id] = tr
            return True

        def _emit_live_status(state_lbl: str) -> None:
            if self.policy.live_status_path is None and self.progress_callback is None:
                return
            with run.lock:
                snap = self._build_live_status_snapshot(run, state_lbl)
            if self.policy.live_status_path is not None:
                _atomic_write_json(self.policy.live_status_path, snap)
            if self.progress_callback is not None:
                self.progress_callback(snap)

        def _heartbeat_loop() -> None:
            while not heartbeat_stop.wait(timeout=0.45):
                try:
                    self._poll_control_and_budgets(run.t0)
                    _emit_live_status("draining" if self._drain_event.is_set() else "running")
                except Exception as exc:  # without this thread neither a stop nor the deadline would come through
                    warnings.warn(f"a heartbeat of the harvest raised {type(exc).__name__}: {exc}", stacklevel=2)

        if cache_jsonl is not None:
            cache_jsonl.parent.mkdir(parents=True, exist_ok=True)

        if pending or overbudget_to_recompact:
            if cache_jsonl is not None:
                cache_jsonl.open("ab").close()  # a cache that cannot be written ends the run here, before the first call
            self._poll_control_and_budgets(run.t0)
            _emit_live_status("running")
            hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
            # Pool sized generously so hot-increasing max_concurrency via control.json scales immediately!
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(4, self.policy.max_concurrency * 2))
            ended_by = ""
            with _ending_signals_raise():
                try:
                    hb_thread.start()
                    futs = [pool.submit(_solve, it) for it in pending]
                    futs += [pool.submit(_recompact, it) for it in overbudget_to_recompact]
                    for fut in concurrent.futures.as_completed(futs):
                        self._poll_control_and_budgets(run.t0)
                        if fut.result():
                            _emit_live_status("draining" if self._drain_event.is_set() else "running")
                except BaseException as exc:
                    ended_by = "error" if isinstance(exc, Exception) else "interrupted"
                    with self._rt_lock:
                        self._stop_now_locked(ended_by)
                    raise
                finally:
                    heartbeat_stop.set()
                    try:
                        pool.shutdown(cancel_futures=True)  # each worker stores its trace before it ends
                        hb_thread.join(timeout=1.5)
                    finally:  # a second Ctrl-C does not wait for the workers
                        self._leave_event.set()
                        if ended_by and self.policy.live_status_path is not None:
                            with contextlib.suppress(OSError):
                                _atomic_write_json(self.policy.live_status_path, self._build_live_status_snapshot(run, ended_by))

        ordered: list[HarvestedTrace] = []
        for it in items:
            tr = run.traces.get(it.task_id) or run.cut.get(it.task_id)
            ordered.append(tr or _ItemLog().trace(it, _DEFERRED))
        deferred_cnt = sum(1 for t in ordered if t.provenance == _DEFERRED)

        admitted = [t for t in ordered if t.verified]
        rejected = sum(1 for t in ordered if not t.verified and t.provenance == "rejected_unsolved")

        pass_by_turn: dict[str, int] = {}
        prov_counts: dict[str, int] = {}
        model_counts: dict[str, int] = {}
        for t in ordered:
            prov_counts[t.provenance] = prov_counts.get(t.provenance, 0) + 1
            if t.verified and t.teacher_model:
                model_counts[t.teacher_model] = model_counts.get(t.teacher_model, 0) + 1
            if t.solved_at_turn is not None:
                k = f"turn_{t.solved_at_turn}"
                pass_by_turn[k] = pass_by_turn.get(k, 0) + 1

        call_lats = sorted(run.latencies_ms)
        elapsed_s = max(1e-4, time.perf_counter() - run.t0)
        mean_words = (
            sum(t.cot_word_count for t in admitted) / float(len(admitted)) if admitted else 0.0
        )
        step_errors: Counter[str] = Counter()
        for t in ordered:
            step_errors.update({m[1] for m in map(_STEP_ERROR_RE.match, t.failed_attempts) if m})

        final_snap = self._build_live_status_snapshot(run, self._stopped_reason)
        if self.policy.live_status_path is not None:
            _atomic_write_json(self.policy.live_status_path, final_snap)
        if self.progress_callback is not None:
            self.progress_callback(final_snap)

        p_vs_c = final_snap["pace_vs_ceiling"]
        cutoffs = (
            self.client.thinking_budget_cutoffs  # type: ignore[attr-defined]
            if hasattr(self.client, "thinking_budget_cutoffs")
            else 0
        )

        receipt = HarvestTelemetryReceipt(
            total_items=len(ordered),
            verified_admitted=len(admitted),
            rejected_unsolved=rejected,
            admission_rate=round(len(admitted) / float(max(1, len(ordered))), 4),
            pass_by_turn=dict(sorted(pass_by_turn.items())),
            provenance_breakdown=dict(sorted(prov_counts.items())),
            models_used_breakdown=dict(sorted(model_counts.items())),
            cot_compacted_count=sum(1 for t in admitted if t.cot_compacted),
            mean_cot_words=round(mean_words, 1),
            total_api_calls=sum(t.api_calls for t in ordered),
            total_prompt_tokens=sum(t.prompt_tokens for t in ordered),
            total_completion_tokens=sum(t.completion_tokens for t in ordered),
            p50_call_latency_ms=_percentile(call_lats, 0.50),
            p95_call_latency_ms=_percentile(call_lats, 0.95),
            wall_clock_seconds=round(elapsed_s, 2),
            verified_traces_per_second=round(sum(t.verified for t in run.new.values()) / elapsed_s, 3),
            deferred_by_deadline_or_budget=deferred_cnt,
            stopped_reason=self._stopped_reason,
            kept_output_tokens_est=int(p_vs_c["kept_output_tokens_est"]),
            token_yield_ratio=float(p_vs_c["token_yield_ratio"]),
            hedged_calls_launched=int(p_vs_c["hedged_calls_launched"]),
            hedged_wins=int(p_vs_c["hedged_wins"]),
            thinking_budget_cutoffs=int(cutoffs),
            effective_thinking_budget_final=int(final_snap["effective_thinking_budget_tokens"]),
            estimated_ceiling_traces_per_second=float(p_vs_c["estimated_ceiling_traces_per_s"]),
            pace_fraction_of_ceiling=float(p_vs_c["pace_fraction_of_ceiling"]),
            worker_utilization=float(p_vs_c["worker_utilization"]),
            per_model_telemetry=final_snap["per_model_telemetry"],
            control_events_applied=tuple(final_snap["control_events_applied"]),
            length_cutoffs=sum(t.length_cutoffs for t in ordered),
            items_with_length_cutoff=sum(1 for t in ordered if t.length_cutoffs > 0),
            call_failed=sum(1 for t in ordered if t.provenance == "call_failed"),
            effective_caps={
                "max_solve_tokens": self.policy.max_solve_tokens,
                "thinking_budget_tokens": self.policy.thinking_budget_tokens,
                "effective_thinking_budget_final": int(final_snap["effective_thinking_budget_tokens"]),
                "control_file_thinking_budget_tokens": self._control_thinking_budget,
                "escalation_thinking_budget_tokens": self.policy.escalation_thinking_budget_tokens,
                "max_stream_seconds": self._effective_max_stream_s,
                "cot_max_words": self.policy.cot_max_words,
                "max_compact_tokens": self.policy.max_compact_tokens,
                "turns": len(self.policy.temperature_ladder),
            },
            session_items=len(run.new),
            cached_items=len(run.traces) - len(run.new),
            session_api_calls=run.api_calls,
            step_errors=dict(sorted(step_errors.items())),
        )
        return ordered, receipt
