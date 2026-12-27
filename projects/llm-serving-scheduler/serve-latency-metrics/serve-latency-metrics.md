## The metrics serving papers report

DistServe (OSDI 2024) frames serving quality as two latency targets, TTFT for how quickly an answer starts and TPOT for how quickly it streams. Targets like these are called service level objectives (SLOs). The share of requests that meet both is the SLO attainment, and the highest request rate at which that share stays above a goal such as 90% is called goodput. NVIDIA's benchmarking docs define inter-token latency the same way as TPOT, as end-to-end latency minus TTFT, divided by the output tokens minus one.

## Why the 99th percentile

Averages hide the users who had a bad time. The 99th percentile is the experience of the unluckiest 1 in 100 requests, and it is usually the first number to explode when a server is overloaded.