Host-side logs from g5.2xlarge i-0deb392e437bfc0a4 (IP 100.48.58.117) for django-verified231-30turns-v3.

Copied off the box 2026-11-18 before Stop.

Included
- django-paired.log          unattended B0/B1 driver
- django-prefetch.log        background sweb.eval image pulls
- paired_django_cycle.py / paired_django_loop.sh  live copies
- prepare-failures/          the 5 IDs whose prebuilt control failed
- vllm-B0.work.log / vllm-B1.work.log  smaller copies from ~/work/logs
- vllm-B0.tail.log / vllm-B1.tail.log  last 200KB of /tmp/vllm-B*.log
- vllm-B0.errors.log / vllm-B1.errors.log  Traceback + ERROR line extracts

Not in git (GitHub 100MB file cap)
- /tmp/vllm-B0.log  142MB
- /tmp/vllm-B1.log  328MB
Those remain on the instance EBS until Terminate. Stop keeps them.
