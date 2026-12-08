# All modes are foreground tasks; exit releases model and kernel tensors.
param(
    [ValidateSet('demo', 'build', 'test', 'evaluate', 'model', 'profile', 'setup')]
    [string]$Mode = 'demo'
)
[string[]]$entryArgs = @(switch ($Mode) {
    'demo' { @('demo.py') }
    'build' { @('attention.py') }
    'test' { @('test_attention.py') }
    'evaluate' { @('evaluate.py') }
    'model' { @('model_evaluate.py') }
    'profile' { @('profile_attention.py') }
    'setup' { @('setup_cuda.py') }
})
& wsl.exe -d Ubuntu-24.04 --cd $PSScriptRoot -- /home/dev/venvs/llm-engine/bin/python @entryArgs
exit $LASTEXITCODE
