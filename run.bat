@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Sweeper RL Launcher
if not exist ".venv\Scripts\python.exe" (
  echo First run: setting up the local Python environment ...
  call setup_env.bat
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
:menu
cls
echo ================================================================
echo   Sweeper Robot RL Platform - Launcher
echo ================================================================
echo   1. Manual mode (keyboard W A S D + SPACE)   practice_01
echo   2. Rule policy demo                          practice_03
echo   3. DQN policy demo                           hidden_05
echo   4. Random policy demo (baseline)             practice_01
echo   5. Map editor (sliders + drawing tools)
echo   6. Evaluate random/rule/dqn x seeds 0-4      data/maps
echo   7. Train a new DQN (about 4 minutes)
echo   0. Exit
echo ----------------------------------------------------------------
set /p choice=Select [0-7]: 
if "%choice%"=="1" goto run_manual
if "%choice%"=="2" goto run_rule
if "%choice%"=="3" goto run_dqn
if "%choice%"=="4" goto run_random
if "%choice%"=="5" goto run_editor
if "%choice%"=="6" goto run_eval
if "%choice%"=="7" goto run_train
if "%choice%"=="0" goto end
goto menu

:run_manual
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_01.json
pause
goto menu

:run_rule
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_03.json --policy rule
pause
goto menu

:run_dqn
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps_hidden/hidden_05.json --policy dqn --model runs/dqn/final_model.zip
pause
goto menu

:run_random
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy random
pause
goto menu

:run_editor
.venv\Scripts\python.exe -m sweeper_rl.ui.editor
pause
goto menu

:run_eval
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn --seeds 0-4 --out runs/eval_launcher --model dqn=runs/dqn/final_model.zip
echo.
echo Done. Open runs\eval_launcher\summary.md
pause
goto menu

:run_train
.venv\Scripts\python.exe -m sweeper_rl.rl.train --algo dqn --map random --timesteps 1500000 --seed 11 --n-envs 4 --out runs/dqn_launcher
echo.
echo Done. Model: runs\dqn_launcher\final_model.zip
pause
goto menu

:end
endlocal
exit /b 0
