# Example questions

These are the initial prompts for `output_reliance_software` in the [hypothetical lab study](../../runbook.md#hypothetical-frontier-lab-study). Start with the three calls about public models on the median capability path.

| Prompt | What the respondent estimates |
| --- | --- |
| [Direct](direct.txt) | Annual incident count, loss per incident and its components, counts of large losses, the lab's own loss and expected annual societal harm |
| [Event chain](chain.txt) | The same incident count from opportunities and stage probabilities, without seeing the direct answer |
| [Parent category](parent.txt) | Expected annual harm from reliance on AI outputs across the whole category (`n_failure_output_reliance`) and the part outside its scenarios |

Each file contains the system prompt, user prompt and answer schema. Only the 100-column wrapping differs from the submitted text.

Compare the direct question for [models that aren't public yet](not-yet-public.diff) and for the [fastest of 15 paths](fastest-trajectory.diff). The diffs show only changed lines. [Follow-ups](../../methodology.md#event-populations-and-frequency) depend on earlier answers, so a [dry run](../../runbook.md#a-small-study) saves only the initial requests in `calls/*/request.json`.

## Regenerating

The [example test](../../tests/test_example_questions.py) renders the prompts from committed inputs. Regenerate only after an intentional change to the questions or those inputs. Use a clean checkout and a new output directory.

```sh
uv run --frozen catmodel study config/studies/hypothetical-frontier-lab ../hfl-dry-run --dry-run
uv run --frozen python scripts/render_example_questions.py ../hfl-dry-run/public-study
```
