# DeepSeek-V4.1-Flash-1017 theoretical model

This configuration is a local analytical projection of the official model config. It uses FP8 dynamic linear weights and FP4 routed experts, BF16 residual and normalization paths, FP8 KV cache, DSA sparse attention, Engram RAM tables, and DSpark speculative decoding.

The configuration is for IFSim theoretical planning. It does not contain model weights and does not claim measured kernel performance.

## v2.24.49

Use `pro6000_replay.py` for the primary 10,000-page sweep. It runs each
integer concurrency that can reserve all requested positions, for seeds 2,
5 and 7. `pro6000_extended.py` and its `--tail` invocation separately test
C=18–27 with 65,536 logical pages. Run `pro6000_report.py` after all three
to verify and update the documentation. All current outputs start with
`pro6000-p0-`. Other search and layer data are historical snapshots.

The local text model maps the official configuration at
[08c8657](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json).
The 40 backbone layers consume only the first 40 compression entries.
The operator cards are generated with `pro6000_p0_ledger.py` followed by
`pro6000_operator_cards.py`. The legacy visualizations describe v2.24.48.
