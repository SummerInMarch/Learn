# 在项目一已验证的 WSL 环境中运行；不安装或替换现有环境。
param(
    [ValidateSet('demo', 'test', 'evaluate', 'legacy-demo', 'legacy-evaluate')]
    [string]$Mode = 'demo'
)

[string[]]$entryArgs = @(switch ($Mode) {
    'demo' { @('demo_optimized.py', '--check') }
    'test' { @('-m', 'unittest', '-v', 'test_speculative', 'test_fast_runtime') }
    'evaluate' { @('evaluate_optimized.py') }
    'legacy-demo' { @('demo.py', '--check') }
    'legacy-evaluate' { @('evaluate.py') }
})
& wsl.exe -d Ubuntu-24.04 --cd $PSScriptRoot -- /home/dev/venvs/llm-engine/bin/python @entryArgs
exit $LASTEXITCODE
