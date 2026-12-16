@echo off
rem Pokretanje scenarija u rendereru, npr.:  fluid S12    fluid S4 S5    fluid S13 --gif karman.gif
rem Program sam prelazi u folder renderer/ (config, asseti, shaderi); putanje snimaka su u odnosu na trenutni folder.
"%~dp0build\fluid-app\Release\FluidApp.exe" %*
