
import math


def serving_metrics(requests: list[dict]) -> dict:
    """
    Returns latency percentiles and throughput for a finished serving run.
    """

    ttft = []
    tpot = []
    tbt = []
    e2e = []

    total_tokens = 0
    earliest_arrival = float("inf")
    last_token_time = float("-inf")

    for req in requests:
        arrival = req["arrival_ms"]
        tokens = req["token_ms"]

        # Track throughput timing
        earliest_arrival = min(earliest_arrival, arrival)

        if not tokens:
            continue

        total_tokens += len(tokens)

        first_token = tokens[0]
        last_token = tokens[-1]

        last_token_time = max(last_token_time, last_token)

        # TTFT: first token - arrival
        ttft.append(first_token - arrival)

        # E2E: last token - arrival
        e2e.append(last_token - arrival)

        # TPOT and TBT require at least 2 tokens
        if len(tokens) >= 2:
            tpot.append(
                (last_token - first_token) / (len(tokens) - 1)
            )

            # Collect every gap between consecutive tokens
            for j in range(len(tokens) - 1):
                tbt.append(tokens[j + 1] - tokens[j])

    # Nearest-rank percentile
    def percentile(values, p):
        if not values:
            return None

        values = sorted(values)
        k = max(1, math.ceil(p * len(values) / 100))

        return float(values[k - 1])

    # Throughput: tokens per second
    if total_tokens > 0 and last_token_time > float("-inf"):
        duration_ms = last_token_time - earliest_arrival
        throughput = (
            total_tokens / (duration_ms / 1000)
            if duration_ms > 0 else float("inf")
        )
    else:
        throughput = 0.0

    return {
        "ttft_p50": float(percentile(ttft, 50)),
        "ttft_p99": float(percentile(ttft, 99)),
        "tpot_p50": (
            float(percentile(tpot, 50)) if tpot else None
        ),
        "tbt_p99": (
            float(percentile(tbt, 99)) if tbt else None
        ),
        "e2e_p99": float(percentile(e2e, 99)),
        "throughput_tok_s": float(throughput)
    }
