@echo off
call "C:\Users\USER\Documents\projects\strata-inkling\inkling-rocm\scripts\env_rocm.bat" || exit /b 1
cmake -S "C:\Users\USER\Documents\projects\strata-inkling\ext\llama.cpp" -B "C:\Users\USER\Documents\projects\strata-inkling\build-hip" -DLLAMA_BUILD_EXAMPLES=ON || exit /b 1
cmake --build "C:\Users\USER\Documents\projects\strata-inkling\build-hip" --target llama-eval-callback || exit /b 1
echo done
