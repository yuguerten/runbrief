# Real-world training-log datasets

This snapshot adds public training logs from the Hugging Face Hub, CleanRL, and OpenML to the
synthetic dataset suite. Each dataset lives in its own MLflow store under the local, ignored
`data/datasets/` directory; the database and cached source files are not tracked in Git.

| Source | Experiments | Runs | Metric series | Coverage |
| --- | ---: | ---: | ---: | --- |
| Hugging Face Hub | 4 | 180 | 2,402 | Whisper ASR, T5 summarization, OPUS-MT translation, DistilBERT text classification |
| CleanRL | 3 | 30 | 553 | Breakout, HalfCheetah, CartPole |
| OpenML | 3 | 48 | 266 | Credit-g, diabetes, iris classification runs |

The importers preserve the public run names, parameters, metric histories, statuses, and source
links. Hub imports use anonymous access and download model cards and training logs only; they do not
download model weights or predictions. CleanRL imports use TensorBoard logs and README metadata.
OpenML imports use public run descriptions and result records.

Source metadata is recorded in each local store and summarized in its `SOURCES.md` file. Hugging
Face and CleanRL repositories have pinned revisions where available. License values come from the
source metadata; `unknown` is left explicit and should not be read as permission to redistribute.
OpenML task and dataset links are listed separately, since the API does not provide a license for
the run descriptions themselves.

To generate the time-series synthetic dataset, install its optional dependency with
`uv sync --extra timeseries-datasets`.

## Validation

The offline importer tests pass for Hub parsing, CleanRL parsing, and OpenML records. Current local
stores contain the run and metric-series counts shown above. Real-world results are probed on the
same generated question set and compared with the official MLflow MCP tools by the generic benchmark.
