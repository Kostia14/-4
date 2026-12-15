@echo off

set /p P=Enter number of MPI processes: 

"D:\MPI\Bin\mpiexec.exe" -n %P% "%~dp0Lab4.exe"

pause