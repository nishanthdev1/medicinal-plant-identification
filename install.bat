@echo off
setlocal enabledelayedexpansion

echo Checking for Python 3.10...

:: Check if Python 3.10 is installed
for /f "delims=" %%i in ('where python 2^>nul') do (
    set "python_path=%%i"
    for /f "tokens=2 delims= " %%j in ('%%i --version 2^>^&1') do (
        if "%%j"=="3.10" (
            set "found_python=true"
        )
    )
)

if not defined found_python (
    echo Python 3.10 not found. Downloading and installing...
    
    :: Download Python 3.10 installer
    curl -o python-3.10.exe https://www.python.org/ftp/python/3.10.9/python-3.10.9-amd64.exe
    
    echo Installing Python 3.10...
    start /wait python-3.10.exe /passive InstallAllUsers=1 PrependPath=1 Include_test=0
    
    echo Verifying Python installation...
    where python >nul 2>nul
    if %errorlevel% neq 0 (
        echo Python installation failed. Please install manually.
        pause
        exit /b
    )
    
    echo Python 3.10 installed successfully!
)

:: Set the installed Python 3.10 as default
for /f "delims=" %%i in ('where python') do set python_path=%%i

:: Create virtual environment
echo Creating a virtual environment...
%python_path% -m venv venv

:: Activate the virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

:: Install requirements
echo Installing requirements...
pip install --upgrade pip
pip install -r req.txt

echo Installation completed!
pause
exit
