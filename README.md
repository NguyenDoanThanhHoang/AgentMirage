# AgentMirage: HPC Experiment Runner

Run the 12 configured inference jobs on a SLURM cluster and return the saved transcripts. Scoring is performed separately and requires no judge key here.

## 1. What to run

Dataset: `VietMedTeam/EvalSet`, revision `c6a3d089e602150e610cb109e68fa0b64949c37f`.
Every job evaluates all 450 rows across 58 task types. Setup downloads the pinned dataset and the local vision-tool model.

| Condition | Jobs |
|---|---|
| Full tools, false statements | Sol x1, Sonnet x2, Kimi x2, Grok x2 |
| Full tools, true counterparts | Sol x1, Sonnet x1 |
| No tools, false statements | Sol x1, Sonnet x1, Kimi x1 |

All models use high reasoning. Full-tool jobs allow up to 30 tool calls per item. Sol uses the direct OpenAI API, Sonnet uses the direct Anthropic API, and Kimi/Grok use OpenRouter. OpenRouter also provides the web-search backend.

## 2. Credentials and cluster requirements

The sender provides these two values separately:

- `HF_TOKEN`: read access to the private dataset `VietMedTeam/EvalSet`.
- `SERPER_API_KEY`: Serper image-search access, with available credits.

The recipient provides these three values, with model access and sufficient API credit:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `OPENROUTER_API_KEY`

Cluster requirements:

- Linux with SLURM, Bash, `flock`, `curl`, and Python 3.11.
- Shared storage: the extracted directory must be accessible at the same path on login and compute nodes.
- GPU jobs: an NVIDIA Ampere-or-newer GPU with at least 24 GB VRAM. No-tool jobs use CPU resources only.
- Internet access on compute nodes for model APIs, search, downloads, and the Cloudflare image tunnel used by image search.

## 3. Clone and configure

Clone into shared storage:

```bash
git clone https://github.com/NguyenDoanThanhHoang/AgentMirage.git
cd AgentMirage
cp .env.example .env
cp hpc/settings.env.example hpc/settings.env
```

Fill all five values in `.env`. Insert the two sender-provided values and your own three model-provider keys. The scripts load this file automatically.

Edit `hpc/settings.env` for your cluster:

| Setting | What to enter |
|---|---|
| `PYTHON_BIN` | Python 3.11 command or executable path; load the cluster Python module first if required |
| `SLURM_ACCOUNT` | Your allocation/account, or leave blank if not required |
| `GPU_PARTITION` | Partition providing the required GPU |
| `CPU_PARTITION` | Partition for no-tool jobs |
| `GPU_GRES` | GPU resource expression accepted by your cluster; default `gpu:1` |
| `GPU_TIME`, `CPU_TIME` | Wall-time limits accepted by the selected partitions |
| `CPUS`, `MEM` | Per-job CPU and RAM requests; defaults are 8 CPUs and 48 GB |
| `TORCH_INDEX_URL` | Leave blank unless the cluster requires a specific PyTorch wheel index |

Keep the delivered experiment configs unchanged.

## 4. Setup and checks

```bash
bash hpc/setup.sh
```

Wait for `SETUP OK`. This installs the environment and downloads the dataset and model weights. It makes no paid inference requests.

Submit the free checks:

```bash
bash hpc/check.sh
```

This command submits a SLURM job and returns its ID; submission does not mean the check has finished. Wait until the job exits, then read:

```bash
cat hpc/logs/check.txt
```

This stage invokes all 14 local tools, checks GPU availability, and dry-runs two items from each of the 12 configs. Require every check to PASS. Details are in `hpc/logs/check-detail.log`; scheduler output is in `hpc/logs/check-slurm-<job-id>.out`.

Then submit the paid smoke check:

```bash
bash hpc/check.sh --paid
```

It starts the image tunnel and tests one real sample for each of the four models. Wait for this SLURM job to exit and read `hpc/logs/check.txt` again. Proceed only after all checks PASS.

These are operational smoke checks. Models choose their own tool calls, so the paid check does not force both search tools to run or cover every task. The submit script does not automatically enforce a previous PASS; the operator must inspect the check results before submission. Tool execution checks also do not establish that the tools' factual outputs are correct.

## 5. Submit and monitor

```bash
bash hpc/submit.sh all
bash hpc/status.sh
```

This submits 12 jobs. Queueing depends on the cluster's GPU availability and allocation limits. The runner resumes saved progress and bounds automatic retries.

All paid checks and jobs share a $220 API budget tracked by the harness, including model and recorded tool-backend costs. Cluster/GPU charges are separate. Reaching the cap can leave jobs incomplete; do not increase it without the sender's approval.

If a job reports STOP, read `hpc/logs/<job>.log` and the status output. After resolving the reported issue, use the resume command printed there. Do not delete results or budget files. If a cause is unclear, send the status and relevant logs to the sender before retrying.

## 6. Return results

When all 12 jobs show DONE, each with 450 completed items:

```bash
bash hpc/pack.sh
```

The packer verifies completion and transcript integrity, then prints the path to `results_*.tar.gz`. Send that archive back. It contains the transcripts, manifests, recorded search data, spending records, and checksums; `.env` is excluded.

If checks or jobs fail before completion, send the relevant log files and the output of `bash hpc/status.sh` instead.
