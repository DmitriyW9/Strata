#!/bin/sh
# Замер производительности ТЕКУЩЕГО движка (engine-cuda12/strata 0.1.70 +
# Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata) тем же strata-bench.py, что и на форке.
# Сервер должен быть запущен заранее (run-qwen-nvfp4-gptq.pcie-auto.sh) на
# http://127.0.0.1:8080. Метка по умолчанию ...-cur0170-splitauto, чтобы
# результаты не затёрли замеры форка (...-split18 / ...-split15).
# 262k требует --chars-per-token 3.3 (см. REPORT-split18-vs-split15.md на форке):
# токенайзер даёт ~3.38 симв/токен и промпт впритык не проходит в окно 262144.
cd "/home/dmitriy/projects/ai/LLM/Strata" || exit 1
LABEL="${1:-qwen3.8-flash-next-gptq-nvfp4-cur0170-splitauto}"
LOG="${2:-./strata-qwen-nvfp4-gptq.pcie-auto.log}"
URL="${3:-http://127.0.0.1:8080}"
exec "/home/dmitriy/projects/ai/LLM/Strata/.venv/bin/python" \
  "/home/dmitriy/projects/ai/LLM/strata-nvfp4/bench/results/2026-09-29-rtx3090-epyc-milan/data/strata-bench.py" \
  --url "$URL" \
  --model qwen3.8-flash-next-gptq-nvfp4 \
  --label "$LABEL" \
  --contexts 8k,32k,64k,128k \
  --repeats 3 \
  --chars-per-token 3.3 \
  --log "$LOG"
