# Readable-summary snapshot

`golden-poisson-summary.md` is the [README quickstart](../../../README.md#quickstart) report for the [golden Poisson example](../../../config/setups/golden-poisson/README.md). It summarizes the replay at the default levels plus 0.95 and 0.98. To keep the snapshot independent of the checkout and CI runner, the header uses `<analysis>` for the analysis digest and documentation links use `main` for the reducer commit. `tests/test_golden_poisson.py` runs the example through the CLI and compares its summary with this file.

Regenerate it only for a reviewed, intentional change, and say in the pull request what changed and why. From the repository root, with new output directories:

```sh
uv run --frozen catmodel setup build \
  --spec config/setups/golden-poisson/setup.json \
  --plan config/setups/golden-poisson/plan.json \
  --evidence config/setups/golden-poisson/evidence \
  --setup-id golden-poisson --output /tmp/golden-setup
uv run --frozen catmodel run --setup /tmp/golden-setup --output /tmp/golden-run
uv run --frozen catmodel results replay --setup /tmp/golden-setup \
  --capture /tmp/golden-run/capture --level 0.95 --level 0.98 \
  --output /tmp/golden-replay
uv run --frozen catmodel results summary \
  --results /tmp/golden-replay/results.json --output /tmp/golden-summary
sed -E -e 's/(\*\*Analysis:\*\* `)[0-9a-f]{12}(`)/\1<analysis>\2/' \
  -e 's@/blob/[0-9a-f]{40}/@/blob/main/@g' \
  /tmp/golden-summary/summary.md > tests/fixtures/summary/golden-poisson-summary.md
```

The [hand derivation](../../../config/setups/golden-poisson/README.md#hand-derivation) gives the values that the test checks numerically in a replay of the run.
