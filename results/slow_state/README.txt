Records of the 256K decode-speed investigation (docs/02_results.md section 11.8).
probe_a/b/c, sampler_b/c, d1_with_stray_hog_audit : before the unembedding guard existed (a, c slow; b fast; c continues into a stress test that crashed the engine; d1 = a retry with the stray stress process still alive).
probe_e1..e3, sampler_e1..e3, catch_eviction_summary : after the guard, three clean attempts with no stress (e2 slow with a healthy unembedding product).
guard_test_*.txt : the guard tested with the matrix put into pinned host memory on purpose.
SAMPLER BUG in sampler_b.csv and sampler_c.csv (fixed afterwards, files kept as recorded): a process that appears under two adapter IDs (dwm.exe does) had its value
overwritten by the last instance, so dwm_ded reads 0 and other_ded excludes dwm. sampler_e*.csv are correct. "dedicated" per process is the allocated amount: dwm.exe shows 7.2-7.7 GiB in every
e* run while the adapter total (adapter_ded) stays at 22.9-23.9 GiB with the engine at 21-22.3 GiB, so it is not all resident in VRAM.
