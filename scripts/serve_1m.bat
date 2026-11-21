@echo off
rem OpenAI-compatible local endpoint for Inkling-2-Mini UD-Q8_K_XL at the full 1,048,576-token context on an RX 7900 XTX.
rem   serve_1m.bat [extra llama-server args]      -> http://127.0.0.1:8080/v1/chat/completions
rem
rem  * -ctk/-ctv q8_0      Q8 KV cache (global KV is 8 slots x 1,048,576 cells x 2176 B = 17.0 GiB, resident in VRAM)
rem  * --cpu-moe           all routed experts (18.3 GiB) stay in host RAM; large batches stream them to the GPU
rem  * -fa on              required for the fused relative-bias attention kernel and for Q8 V
rem  * -np 1 -kvu          one sequence: the fused kernel needs cell index == token position
rem  * -b/-ub 2048         prefill chunk (memory-bounded chunked prefill; no tokens are dropped between chunks)
rem  * -cram 0, ctx-checkpoints 0   no host prompt cache / SWA checkpoints (RAM is needed for the experts)
rem  * --no-context-shift   never evict old context
rem Close browsers and other large processes first: 18.3 GiB of experts must stay resident in the 32 GB of RAM.
setlocal
if not defined INKLING_ROOT set "INKLING_ROOT=%~dp0..\.."
for %%I in ("%INKLING_ROOT%") do set "INKLING_ROOT=%%~fI"
if not defined INKLING_MODEL set "INKLING_MODEL=%INKLING_ROOT%\models\Inkling-2-Mini-UD-Q8_K_XL.gguf"
if not defined INKLING_CTX set "INKLING_CTX=1048576"
call "%~dp0run_llama.bat" llama-server.exe -m "%INKLING_MODEL%" --host 127.0.0.1 --port 8080 -c %INKLING_CTX% -b 2048 -ub 2048 ^
  -ngl 99 --cpu-moe -ctk q8_0 -ctv q8_0 -fa on -np 1 -kvu --no-context-shift -cram 0 --ctx-checkpoints 0 ^
  --jinja --no-warmup --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 %*
