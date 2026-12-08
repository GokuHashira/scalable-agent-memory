# Scripts for the studies in `docs/studies/`

These scripts produced every result in [`docs/studies/`](../../docs/studies/README.md):
- the million-token LongMemEval_M histories,
- the read-time LLM and poisoning studies,
- the haystack and attention-head analyses,
- the follow-up checks X1–X9 and the second judge.

They ran on a second university Slurm cluster. On the cluster they were deployed under `$NEXUS_ROOT/nexus/`, which
is why job commands call `$B/nexus/<script>`.

Cluster-specific values are placeholders. Set them before running:

| Variable | Meaning |
|---|---|
| `NEXUS_ROOT` | Project base directory on the cluster (holds `repo/`, `data/`, `runs/`, `nexus/`) |
| `NEXUS_PROJECT_DIR` | Storage allocation that contains `NEXUS_ROOT` (used only by `relocate.sh`) |
| `NEXUS_HOST` | Cluster login host (used only by `deploy.sh`) |
| `CONDA_BASE` | Miniconda installation used to build the environments |
| `HF_CACHE_ROOT` | Large directory for the Hugging Face model cache (gpt-oss-120b) |
| `SLURM_ACCOUNT` | Slurm account the workers are charged to (`submit.sh`); pass it as `sbatch -A` for the one-off `*.sbatch` jobs |

Every job sources `env_nexus.sh`. `make_tasks_*.sh` writes one task list per experiment group, and
`worker.sbatch` runs the task lists. [`docs/studies/results/RUN_MANIFEST.md`](../../docs/studies/results/RUN_MANIFEST.md)
gives the exact command behind every run.
