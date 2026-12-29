@echo off
setlocal
if not defined RUSTFLAGS set "RUSTFLAGS=-C target-feature=+simd128"
rustc --edition 2021 --crate-type cdylib -C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort -C strip=symbols %RUSTFLAGS% --target wasm32-unknown-unknown -o "%~dp0harakat.wasm" "%~dp0src\lib.rs"
if errorlevel 1 exit /b %errorlevel%
for %%F in ("%~dp0harakat.wasm") do echo Built %%~fF (%%~zF bytes)
