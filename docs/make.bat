@ECHO OFF
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1

REM Sphinx build entry point. Preserve failures after restoring the directory.
if not defined SPHINXBUILD set "SPHINXBUILD=sphinx-build"
set "SOURCEDIR=."
set "BUILDDIR=_build"

call %SPHINXBUILD% >NUL 2>NUL
if errorlevel 9009 (
    echo.The 'sphinx-build' command was not found. Install Sphinx with:
    echo.    pip install -r requirements.txt
    set "PYFWI_DOCS_EXIT=1"
    goto end
)

set "PYFWI_DOCS_TARGET=%~1"
if not defined PYFWI_DOCS_TARGET set "PYFWI_DOCS_TARGET=help"
call %SPHINXBUILD% -M "%PYFWI_DOCS_TARGET%" "%SOURCEDIR%" "%BUILDDIR%" %SPHINXOPTS% %O%
set "PYFWI_DOCS_EXIT=%ERRORLEVEL%"

:end
popd
exit /b %PYFWI_DOCS_EXIT%
