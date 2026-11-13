# Role-specialized software engineering agents

Research on role-specialized fine-tuning for repository-level software engineering
agents, beginning with a reconstruction of the SWE-Gym OpenHands baseline.

**Start with the [teammate onboarding guide](docs/ONBOARDING.md).** It covers the
repository, pinned training data, the verified free Colab diagnostic, and what
remains before a full 7B training run.

Current status: the 0.5B FP32 Colab T4 diagnostic passed two optimizer steps and
checkpoint saving. The 7B full-fine-tuning configuration is prepared; its distributed
GPU run and SWE-bench evaluation have not been executed.

- [Colab notebook](notebooks/colab_t4_torchtune_smoke.ipynb)
- [Verified diagnostic and results](docs/replication/colab-t4-diagnostic.md)
- [7B configuration and token census](docs/replication/7b-training-config.md)
- [Staging requirements and remaining checks](docs/replication/preflight-review.md)
- [500-issue B0/B1 evaluation runner and preparation](docs/replication/final-evaluation-runner.md)
