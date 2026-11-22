Raw outputs behind docs/02_results.md section 11.9 (all short-context runs, 2026-11-22):
  prof_32k_*.txt        32K prefill by section (INK2_PROF=1: every probe synchronises, so shares, not totals); ks* = split-K of the gate down product
  res_*.txt             32K prefill / decode with a reserved VRAM (--vram-reserve-mib N) to emulate small expert pools
  spec_*.txt            --spec 1 against plain greedy decoding (3.5K real text, 16K repeated text)
  kld_engine_gate*.txt  KL against the llama.cpp CPU reference, gate down product as one GEMM (gate1) and split in 18 (gate18)
  stats_*.txt           [serve-tok] / [serve-host] / [serve-sec] / [serve-gap] lines of the decode accounting runs (8K context)
  fat_*.txt, pool_ch*.txt   transposed fused attention (section 11.11): reference comparison, profiles, tile sweeps, chunk size with a small pool, KL, 128K retrieval
