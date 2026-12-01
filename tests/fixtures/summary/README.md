# Readable-summary snapshot

`golden-poisson-summary.md` is the `summary.md` that the [README quickstart](../../../README.md#quickstart) writes for the [golden Poisson example](../../../config/setups/golden-poisson/README.md): the summary of its run, by the quickstart's own three commands, with the 12-digit analysis digest in its header replaced by `<analysis>`. The digest covers the reducer's provenance, whose Python, platform and package versions differ between CI runners. `tests/test_golden_poisson.py` runs the example through the CLI and compares its summary with this file, so a change to the summary's layout, wording, statuses or rounding, or to the seeded run, shows up as a reviewed diff.

Regenerate it only for a reviewed, intentional change, and say in the pull request what changed and why. From the repository root, with new output directories:

```sh
uv run --frozen catmodel setup build \
  --spec config/setups/golden-poisson/setup.json \
  --plan config/setups/golden-poisson/plan.json \
  --evidence config/setups/golden-poisson/evidence \
  --setup-id golden-poisson --output /tmp/golden-setup
uv run --frozen catmodel run --setup /tmp/golden-setup --output /tmp/golden-run
uv run --frozen catmodel results summary \
  --results /tmp/golden-run/results.json --output /tmp/golden-summary
sed -E 's/(\*\*Analysis:\*\* `)[0-9a-f]{12}(`)/\1<analysis>\2/' \
  /tmp/golden-summary/summary.md > tests/fixtures/summary/golden-poisson-summary.md
```

The snapshot is what a reader of the README sees, withheld tail statistics included: the README says how many there are and why, and `tests/test_golden_poisson.py` checks that count and the summary's other statements against this file. The two tail levels the example derives by hand, 0.95 and 0.98, are not in it; the same test checks them numerically in a replay of the run.
