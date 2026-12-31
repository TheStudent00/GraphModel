---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.chunked_encode_and_mix.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.chunked_encode_and_mix

1. Simulating HTTP 524 on a 2-op `mix_batch` splits cleanly into two 1-op calls and returns both handles in exact order.
2. Simulating HTTP 400 fails immediately without splitting or sleeping.
3. `_chunked_encode_batch` with 25 items dispatches chunks of sizes 12, 12, 1 and returns 25 handles in order.
