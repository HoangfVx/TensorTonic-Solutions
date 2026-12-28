import math


def kv_cache_capacity(num_layers: int, num_kv_heads: int, head_dim: int, bytes_per_value: int,
                      memory_bytes: int, max_seq_len: int, block_size: int, request_lengths: list[int]) -> dict:
    """
    Returns the KV cache bytes per token and how many requests fit with reserved and with paged memory.
    """
    byte_per_token = 2 * num_layers * num_kv_heads * head_dim * bytes_per_value
    reserved_fit = memory_bytes / (byte_per_token * max_seq_len) 
    paged_fit = 0 
    tokens = 0
    for req_length in request_lengths:
        tokens += math.ceil(req_length / block_size) * block_size
        if tokens <= memory_bytes / byte_per_token: 
            paged_fit += 1
        
    output = {
        "bytes_per_token": byte_per_token,
        "reserved_fit": min(math.floor(reserved_fit), len(request_lengths)),
        "paged_fit": paged_fit
    }
    return output
