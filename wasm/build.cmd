@echo off
setlocal
if not defined RUSTFLAGS set "RUSTFLAGS=-C target-feature=+simd128"
pushd "%~dp0"
rem relative paths: the program holds the name of its source, and it should be the same wherever it is built
rustc --edition 2021 --crate-type cdylib -C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort -C strip=symbols %RUSTFLAGS% --target wasm32-unknown-unknown -o harakat.wasm src/lib.rs
if errorlevel 1 popd & exit /b 1
popd
for %%F in ("%~dp0harakat.wasm") do echo Built %%~fF (%%~zF bytes)
