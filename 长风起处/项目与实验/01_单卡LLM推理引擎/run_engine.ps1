# Select a reproducible entry point in the existing WSL virtual environment.
param(
    [ValidateSet('demo', 'serve', 'evaluate', 'test', 'graph')]
    [string]$Mode = 'demo'
)

[string[]]$entryArgs = @(switch ($Mode) {
    'demo' { @('demo.py') }
    'serve' { @('serve.py') }
    'evaluate' { @('evaluate.py') }
    'test' { @('-m', 'unittest', '-v', 'test_generate', 'test_engine') }
    'graph' { @('graph_demo.py') }
})
& wsl.exe -d Ubuntu-24.04 --cd $PSScriptRoot -- /home/dev/venvs/llm-engine/bin/python @entryArgs
exit $LASTEXITCODE
