| [[Run::Experiment version or baseline name]] | [[N::Total tasks evaluated in this run, or completed of total while running]] | [[Pass %::Percentage of all locked unseen test cases passed across all tasks]] | [[Full::Number of tasks passing every locked unseen test]] | [[Part::Number of tasks passing some, but not all, locked unseen tests]] | [[Zero::Number of tasks passing zero locked unseen tests]] |
| --- | --- | --- | --- | --- | --- |
| Vanilla 14B (v1.4 set) | 30 | 15.6% | 0 | 8 | 22 |
| Coordinated Cyclic 4-Solver Board (zero LLM) | 30 | 28.4% | 8 | 1 | 21 |
| Functional v1.4 | 30 | 52.0% | 9 | 14 | 7 |
| Functional v1.5 + On-Demand RNG | 30 | 62.4% | 14 | 8 | 8 |

WARNING: POOL ALERT: 2 task(s) collapsed below 50 cases (SS_087_stdlib_calendar_formatstring, SS_050_tabulate__pipe_line_with_colons).
WARNING: FATAL ERROR ALERT: 2 task(s) errored (SS_087_stdlib_calendar_formatstring, SS_050_tabulate__pipe_line_with_colons).
