import math
import torch


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cache_k: torch.Tensor, cache_v: torch.Tensor) -> dict:
    """
    Returns the attention output for the new token and the caches with its key and value added.
    """    
    q = torch.tensor(q)
    cache_k = torch.tensor(cache_k)
    v = torch.tensor(v)
    cache_v = torch.tensor(cache_v)
    k = torch.tensor(k)
    k = k[None, :]
    cache_k = torch.cat((cache_k, k), dim=0)
    
    w = torch.softmax(cache_k@q / math.sqrt(len(q)), dim=0)
    cache_v = torch.cat((cache_v, v[None, :]), dim=0)
    
    output = w @ cache_v
    
    return  {
        "output": output, 
        "cache_k": cache_k,
        "cache_v": cache_v
    }
