## Paging the KV cache

vLLM borrows the idea of virtual memory pages from operating systems. Each request sees a continuous sequence of logical blocks, while a block table maps them to physical blocks anywhere in GPU memory. New blocks are taken only when the last one is full, so a request wastes at most one partly filled block.

## When memory runs out

If a running request needs a new block and none is free, the server must preempt someone by freeing a request's blocks and recomputing or reloading its cache later. vLLM preempts the request that arrived last, so the earliest requests keep making progress.