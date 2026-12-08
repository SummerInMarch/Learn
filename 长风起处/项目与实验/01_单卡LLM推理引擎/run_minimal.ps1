# Use the isolated WSL environment and the verified local model.
param(
    [ValidateRange(1, 256)]
    [int]$MaxNewTokens = 8
)

& wsl.exe -d Ubuntu-24.04 --cd $PSScriptRoot -- /home/dev/venvs/llm-engine/bin/python generate.py --model models/Qwen2.5-0.5B-Instruct --device cuda --check --trace --max-new-tokens $MaxNewTokens
exit $LASTEXITCODE
