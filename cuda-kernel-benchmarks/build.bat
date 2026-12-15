@echo off
rem Windows build: run from the "x64 Native Tools Command Prompt for VS".
rem Usage: build.bat [arch]   (default sm_86)
set ARCH=%1
if "%ARCH%"=="" set ARCH=sm_86
if not exist bin mkdir bin
if not exist results mkdir results
for %%b in (reduction matmul softmax) do (
    nvcc -O3 -std=c++17 -arch=%ARCH% -lineinfo -Iinclude src\%%b.cu -o bin\%%b.exe || exit /b 1
)
for %%b in (reduction matmul softmax) do (
    bin\%%b.exe > results\%%b.txt
    type results\%%b.txt
    echo.
)
