## Cluster Integration Level

| [[Run::Experiment version or baseline name]] | [[N::Total tasks evaluated in this run, or completed of total while running]] | [[Pass %::Percentage of all locked unseen test cases passed across all tasks]] | [[Full::Number of tasks passing every locked unseen test]] | [[Part::Number of tasks passing some, but not all, locked unseen tests]] | [[Zero::Number of tasks passing zero locked unseen tests]] |
| --- | --- | --- | --- | --- | --- |
| Condition A: Isolated Section Solving (Cluster) | 6 | 75.8% | 2 | 4 | 0 |
| Condition B: Proto-GraphModel v0.1 (Cluster) | 6 | 72.7% | 2 | 3 | 1 |

## Node / Section Level

| [[Run::Experiment version or baseline name]] | [[N::Total tasks evaluated in this run, or completed of total while running]] | [[Pass %::Percentage of all locked unseen test cases passed across all tasks]] | [[Full::Number of tasks passing every locked unseen test]] | [[Part::Number of tasks passing some, but not all, locked unseen tests]] | [[Zero::Number of tasks passing zero locked unseen tests]] |
| --- | --- | --- | --- | --- | --- |
| Condition A: Isolated Section Solving (Node) | 16 | 84.1% | 10 | 6 | 0 |
| Condition B: Proto-GraphModel v0.1 (Node) | 16 | 82.8% | 10 | 5 | 1 |

## Per-Cluster Integration Comparison

| Cluster | Waves / Fns | Isolated Integration % | Proto-GraphModel v0.1 Integration % | RCG Messages | Pyramid Zoom Savings | Quality Gate Alerts |
| --- | --- | --- | --- | --- | --- | --- |
| CL_01_tabulate_align_header | 2 / 4 | 90.9% | 90.9% | 27 | 0.0% (16/16) | 0 |
| CL_02_tabulate_pipe_line | 2 / 2 | 18.2% | 0.0% | 16 | 33.3% (8/12) | 0 |
| CL_03_bottle_parse_auth | 2 / 3 | 81.8% | 81.8% | 38 | 55.6% (12/27) | 0 |
| CL_04_bottle_html_quote | 2 / 2 | 63.6% | 63.6% | 4 | 0.0% (4/4) | 0 |
| CL_05_more_itertools_is_prime | 3 / 3 | 100.0% | 100.0% | 43 | 71.4% (12/42) | 0 |
| CL_06_posixpath_dirname | 2 / 2 | 100.0% | 100.0% | 25 | 75.0% (8/32) | 0 |
