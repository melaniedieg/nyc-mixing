# NYC Income Mixing

Which NYC venues draw visitors from a wider range of estimated incomes than their neighborhood context predicts?

[Interactive map](https://huggingface.co/spaces/mdieg/nyc-inc-mixing) · [Detailed methodology and changelog](METHODOLOGY.md)

## Method

1. **Measure** monthly visitor diversity (Dec 2025–Jul 2026) using normalized entropy across five income groups estimated from visitors’ home Census block groups.
2. **Compare** observed diversity with a random forest baseline, using buffered spatial cross-validation and a spatial-block bootstrap to check stability.
3. **Pool** monthly differences, accounting for sampling uncertainty, model uncertainty, and temporal dependence, then adjust for multiple testing.

The score describes monthly visitor composition. A full rerun requires access to the underlying vendor data.
