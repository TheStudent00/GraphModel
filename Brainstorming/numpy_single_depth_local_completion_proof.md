# Empirical Proof of Local Single-Depth Code Completion on Genuine `numpy.lib` Functions

**Date:** 2026-12-23  
**Model:** `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` (`2.4B` active parameters, `bf16`)  
**Execution Sandbox:** Tower (`<tower-node>`, `localhost/sandbox-runner:latest` + `numpy 2.2.6`)  

## 1. Hypothesis (`@dee` `seq 8505`)

When an existing technical library function (`numpy`, `tensorflow`, etc.) has its `pydoc` docstring and outer verified frame intact, stripping away **one logical depth** into an isolated `ToDo` completion slot reduces synthesis to local IDE-style code completion — solvable within seconds even by a small `2.4B`-active model without needing larger frontier models.

## 2. Results Summary

- **Behavioral Equivalence Pass Rate:** **`10 / 15` (`66.7%`)** against genuine `numpy 2.2.6`
- **AST Clean Splice Rate:** **`15 / 15`** (zero outer lines altered or corrupted)
- **Per-Slot Completion Speed:** Median **`2.43s`**, Mean **`4.14s`**

| NumPy Function | Stripped Logical Depth | Lines (Orig -> Refilled) | Latency | Tower Equivalence |
| :--- | :--- | :--- | ---: | :--- |
| `angle` (`_function_base_impl.py`) | Depth 1 | 2 -> 2 | 1.701s | **PASS** |
| `flip` (`_function_base_impl.py`) | Depth 1 | 5 -> 2 | 6.084s | **FAIL** |
| `rot90` (`_function_base_impl.py`) | Depth 1 | 1 -> 1 | 1.598s | **FAIL** |
| `diff` (`_function_base_impl.py`) | Depth 2 | 3 -> 3 | 2.913s | **PASS** |
| `unwrap` (`_function_base_impl.py`) | Depth 1 | 2 -> 15 | 14.464s | **PASS** |
| `expand_dims` (`_shape_base_impl.py`) | Depth 1 | 1 -> 1 | 2.044s | **PASS** |
| `split` (`_shape_base_impl.py`) | Depth 2 | 2 -> 1 | 2.03s | **PASS** |
| `array_split` (`_shape_base_impl.py`) | Depth 1 | 8 -> 14 | 11.865s | **FAIL** |
| `tile` (`_shape_base_impl.py`) | Depth 3 | 1 -> 1 | 2.138s | **PASS** |
| `kron` (`_shape_base_impl.py`) | Depth 1 | 1 -> 1 | 2.431s | **PASS** |
| `intersect1d` (`_arraysetops_impl.py`) | Depth 2 | 2 -> 2 | 2.893s | **FAIL** |
| `setxor1d` (`_arraysetops_impl.py`) | Depth 1 | 2 -> 2 | 1.937s | **PASS** |
| `diag` (`_twodim_base_impl.py`) | Depth 2 | 1 -> 1 | 1.191s | **PASS** |
| `vander` (`_twodim_base_impl.py`) | Depth 1 | 2 -> 2 | 3.774s | **FAIL** |
| `fill_diagonal` (`_index_tricks_impl.py`) | Depth 2 | 3 -> 1 | 5.062s | **PASS** |
