Host-side logs from g5.2xlarge i-0deb392e437bfc0a4 (IPs 3.235.77.57 then 44.220.173.24) for django-verified231-30turns-r2.

Copied off the box 2026-11-22 after Start. Eval loop 2026-11-20T22:34Z → STOP 2026-11-22T03:19Z.

Included
- r2_django_loop.sh / r2_django_cycle.py / serve_r2.sh / r2_autostop.sh / make_r2_experiment.py  live copies from ~/work
- vllm-R2.tail.log   last 200KB of ~/work/logs/vllm-R2.log
- vllm-R2.errors.log lines matching ^ERROR or ^Traceback

Not in git (GitHub 100MB file cap)
- ~/work/logs/vllm-R2.log  231MB
- /tmp/django-r2.log       gone after Stop/Start (tmpfs)

Those remain on the instance EBS until Terminate. Stop keeps the 231MB vLLM log.
