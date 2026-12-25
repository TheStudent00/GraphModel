---
id: graph_model.continuous_learning_and_detangling.mindseye_consolidation_custodian.check
---

# CHECK — graph_model.continuous_learning_and_detangling.mindseye_consolidation_custodian

1. Zero `local/working` fast-weight or slow detangling LoRA update is promoted to `global/settled` if any settled canary task regresses.
2. Rejected task-quirk fast weights roll back to exact `0.0` residual delta while archiving symbolic/latent conflict lessons in `RCG`.
