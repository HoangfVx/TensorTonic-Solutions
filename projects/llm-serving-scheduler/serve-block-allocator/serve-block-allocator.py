import math

def run_block_allocator(num_blocks: int, block_size: int, operations: list[list]) -> dict:
    """
    Replays append and free operations on a paged KV cache and returns what happened.
    """
    results = []
    block_tables = {}
    
    # Track the number of tokens held by each request
    token_counts = {}

    # Initially, all blocks are free
    free_pool = set(range(num_blocks))

    for operation in operations:
        op = operation[0]
        request_id = operation[1]

        if op == "append":
            n = operation[2]

            # Calculate required blocks based on total tokens
            current_tokens = token_counts.get(request_id, 0)
            new_tokens = current_tokens + n

            required_blocks = math.ceil(new_tokens / block_size)
            current_blocks = len(block_tables.get(request_id, []))

            additional_blocks = required_blocks - current_blocks

            # Check whether enough free blocks are available
            if additional_blocks > len(free_pool):
                results.append("out_of_memory")
                continue

            # Allocate the lowest-numbered free blocks first
            allocated = sorted(free_pool)[:additional_blocks]

            if request_id not in block_tables:
                block_tables[request_id] = []

            block_tables[request_id].extend(allocated)

            # Remove allocated blocks from the free pool
            free_pool.difference_update(allocated)

            # Update token count
            token_counts[request_id] = new_tokens

            results.append("ok")

        elif op == "free":
            # Return all blocks belonging to this request
            if request_id in block_tables:
                free_pool.update(block_tables.pop(request_id))
                token_counts.pop(request_id)

            results.append("ok")

    return {
        "results": results,
        "block_tables": block_tables,
        "free_blocks": len(free_pool)
    } 
