def plan_step(running: list[dict], waiting: list[dict], max_batch: int, token_budget: int, chunked: bool) -> dict:
    """
    Returns {request id: tokens to process} for one continuous batching step.
    """
    # prompt_left = 0 -> decoding
    # prompt_left > 0 -> prefilling
    output = {}
    if chunked:
        for running_request in running:
            if running_request['prompt_left'] == 0:
                output[f"{running_request['id']}"] = 1
                token_budget -= 1
        for running_request in running:
             if running_request['prompt_left'] != 0:
                output[f"{running_request['id']}"] = min(token_budget, running_request["prompt_left"])
                token_budget -= min(token_budget, running_request['prompt_left'])
                if token_budget == 0 or len(output) >= max_batch:
                    return output
    else:
        for running_request in running:
            if running_request['prompt_left'] == 0:
                output[f"{running_request['id']}"] = 1
                token_budget -= 1 
            else:
                output[f"{running_request['id']}"] = running_request['prompt_left']
                token_budget -= running_request['prompt_left']

    if token_budget == 0 or len(output) >= max_batch:
        return output
    else:
        if chunked:
            for waiting_request in waiting:
                output[f"{waiting_request['id']}"] = min(token_budget, waiting_request["prompt_left"])
                token_budget -= min(token_budget, waiting_request['prompt_left'])
                if token_budget == 0 or len(output) >= max_batch:
                    return output
        else:
            for waiting_request in waiting:
                if token_budget >= waiting_request['prompt_left']:
                    output[f"{waiting_request['id']}"] = waiting_request['prompt_left']
                token_budget -= waiting_request['prompt_left']
                if token_budget == 0 or len(output) >= max_batch:
                    return output
    return output  