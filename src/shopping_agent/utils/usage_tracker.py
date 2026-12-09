
from contextvars import ContextVar
from threading import Lock
from time import perf_counter

from langchain_core.callbacks import BaseCallbackHandler


_active_tracker = ContextVar(
    "active_usage_tracker",
    default=None
)


class UsageTracker:

    def __init__(self):

        self.lock = Lock()

        self.started_at = perf_counter()

        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

        self.llm_calls = 0
        self.successful_calls = 0
        self.failed_calls = 0
        self.missing_usage_calls = 0

        self.llm_latency = 0.0

        self.serpapi_calls = 0
        self.node_timings = {}

        self.call_details = []

    def snapshot(self):

        with self.lock:

            return {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "llm_calls": self.llm_calls,
                "successful_calls": self.successful_calls,
                "failed_calls": self.failed_calls,
                "missing_usage_calls": self.missing_usage_calls,
                "llm_latency": round(self.llm_latency, 3),
                "serpapi_calls": self.serpapi_calls,
                "node_timings": dict(self.node_timings),
                "call_details": list(self.call_details),
                "total_latency": round(
                    perf_counter() - self.started_at,
                    3
                ),
            }


def start_tracking():

    tracker = UsageTracker()

    token = _active_tracker.set(tracker)

    return tracker, token


def stop_tracking(token):

    _active_tracker.reset(token)


def get_tracker():

    return _active_tracker.get()


def _extract_usage(response):

    input_tokens = 0
    output_tokens = 0
    total_tokens = 0

    found = False

    # Prefer standardized LangChain usage metadata.
    for group in response.generations:

        for generation in group:

            message = getattr(
                generation, "message", None
            )

            usage = getattr(
                message, "usage_metadata", None
            )

            if not usage:
                continue

            found = True

            input_tokens += int(
                usage.get("input_tokens", 0) or 0
            )

            output_tokens += int(
                usage.get("output_tokens", 0) or 0
            )

            total_tokens += int(
                usage.get("total_tokens")
                or (
                    (usage.get("input_tokens", 0) or 0)
                    + (usage.get("output_tokens", 0) or 0)
                )
            )

    if found:

        return (
            input_tokens,
            output_tokens,
            total_tokens,
        )

    # Fallback to provider-specific metadata.
    llm_output = response.llm_output or {}

    usage = llm_output.get("token_usage")

    if usage:

        input_tokens = int(
            usage.get("prompt_tokens", 0) or 0
        )

        output_tokens = int(
            usage.get("completion_tokens", 0) or 0
        )

        total_tokens = int(
            usage.get("total_tokens")
            or input_tokens + output_tokens
        )

        return (
            input_tokens,
            output_tokens,
            total_tokens,
        )

    return None


class UsageCallback(BaseCallbackHandler):

    def __init__(self, model_name):

        self.model_name = model_name

        self.runs = {}

        self.lock = Lock()

    def _start(self, run_id):

        tracker = get_tracker()

        if tracker is None:
            return

        with self.lock:

            if run_id in self.runs:
                return

            self.runs[run_id] = (
                tracker,
                perf_counter()
            )

        with tracker.lock:

            tracker.llm_calls += 1

    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        **kwargs
    ):

        self._start(run_id)

    def on_llm_start(
        self,
        serialized,
        prompts,
        *,
        run_id,
        **kwargs
    ):

        self._start(run_id)

    def on_llm_end(
        self,
        response,
        *,
        run_id,
        **kwargs
    ):

        with self.lock:

            run = self.runs.pop(run_id, None)

        if run is None:
            return

        tracker, started_at = run

        elapsed = perf_counter() - started_at

        usage = _extract_usage(response)

        with tracker.lock:

            tracker.successful_calls += 1

            tracker.llm_latency += elapsed

            if usage is None:

                tracker.missing_usage_calls += 1

            else:

                input_count, output_count, total = usage

                tracker.input_tokens += input_count

                tracker.output_tokens += output_count

                tracker.total_tokens += total

            tracker.call_details.append({
                "model": self.model_name,
                "status": "success",
                "latency": round(elapsed, 3),
                "input_tokens": usage[0] if usage else None,
                "output_tokens": usage[1] if usage else None,
                "total_tokens": usage[2] if usage else None,
            })

    def on_llm_error(
        self,
        error,
        *,
        run_id,
        **kwargs
    ):

        with self.lock:

            run = self.runs.pop(run_id, None)

        if run is None:
            return

        tracker, started_at = run

        elapsed = perf_counter() - started_at

        with tracker.lock:

            tracker.failed_calls += 1

            tracker.llm_latency += elapsed

            tracker.call_details.append({
                "model": self.model_name,
                "status": "failed",
                "latency": round(elapsed, 3),
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
            })

def record_serpapi_call():

    tracker = get_tracker()

    if tracker is None:
        return

    with tracker.lock:

        tracker.serpapi_calls += 1


def record_node_latency(node_name, elapsed):

    tracker = get_tracker()

    if tracker is None:
        return

    with tracker.lock:

        previous = tracker.node_timings.get(
            node_name, 0.0
        )

        tracker.node_timings[node_name] = round(
            previous + elapsed,
            4
        )
