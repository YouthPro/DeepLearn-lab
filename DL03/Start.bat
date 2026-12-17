@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  set "PY=py"
) else (
  set "PY=python"
)
"%PY%" check.py env
if errorlevel 1 goto failed
:menu
echo.
echo   DL03  Transposed convolution  /  CPU
echo   1. Output shape        2. Write patch
echo   3. Core tests          4. All tests
echo   5. Overlap experiment  6. Open lecture PDF
echo   0. Exit
choice /c 1234560 /n /m "Select [1-6, 0]: "
if errorlevel 7 goto end
if errorlevel 6 goto lecture
if errorlevel 5 goto overlap
if errorlevel 4 goto all
if errorlevel 3 goto core
if errorlevel 2 goto patch
"%PY%" check.py shape
goto menu
:patch
"%PY%" check.py patch
goto menu
:core
"%PY%" check.py core
goto menu
:all
"%PY%" check.py all
goto menu
:overlap
"%PY%" overlap.py
goto menu
:lecture
start "" "DL03_ConvTranspose2d.pdf"
goto menu
:failed
echo Use the Python environment with PyTorch installed. See page 1 of the lecture.
pause
:end
endlocal
