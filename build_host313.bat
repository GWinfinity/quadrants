@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=D:\githbi\quadrants\.tools\llvm-22.1.0\bin;D:\githbi\quadrants\.venv-build313\Scripts;%PATH%"
set "LLVM_DIR=D:\githbi\quadrants\.tools\llvm-22.1.0"
cd /d D:\githbi\quadrants
D:\githbi\quadrants\.venv-build313\Scripts\python.exe -m pip wheel --no-deps --no-build-isolation -w dist .
echo BUILD-EXIT=%ERRORLEVEL%
