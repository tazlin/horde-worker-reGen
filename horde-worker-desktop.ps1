# Windows installer shortcuts run this with Windows PowerShell in STA mode.
# Leave setup, upgrades and launching to the same runtime as the console launcher.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$title = 'AI Horde Worker'
$id = [Guid]::NewGuid().ToString('N')
$marker = Join-Path $PSScriptRoot "bin\desktop-$id.ready"
$startupLock = $null
function Start-ConsoleDashboard {
    # Older releases selected in the wizard do not signal readiness. A LAN bind
    # needs the console's security warning. Offer the normal launcher in both cases.
    $question = "These settings or this worker version require the console launcher. Open a terminal window to continue?"
    if ([System.Windows.Forms.MessageBox]::Show($question, $title, 'YesNo', 'Question') -eq 'Yes') {
        Remove-Item Env:HORDE_WORKER_DESKTOP -ErrorAction SilentlyContinue
        Start-Process -FilePath (Join-Path $PSScriptRoot 'horde-worker.cmd') -WorkingDirectory $PSScriptRoot
    }
}
try {
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'bin\install-consent'))) {
        $message = 'Run the installer to finish setup before opening the desktop dashboard.'
        [void][System.Windows.Forms.MessageBox]::Show($message, $title, 'OK', 'Information')
        exit 1
    }
    $web = Join-Path $PSScriptRoot 'horde_worker_regen\tui\web.py'
    if (-not (Test-Path -LiteralPath $web) -or -not (Select-String -LiteralPath $web -Pattern 'HORDE_WORKER_DESKTOP' -Quiet)) {
        Start-ConsoleDashboard
        return
    }
    # One bootstrap per installation. The OS releases the handle even on a crash.
    # Keeping the empty file avoids a race between release and the next open.
    try {
        $startupLock = [System.IO.File]::Open(
            (Join-Path $PSScriptRoot 'bin\desktop-start.lock'), 'OpenOrCreate', 'ReadWrite', 'None'
        )
    } catch [System.IO.IOException] {
        if (($_.Exception.HResult -band 65535) -notin 32, 33) { throw }
        $message = 'AI Horde Worker is already starting. The dashboard will open when setup finishes.'
        [void][System.Windows.Forms.MessageBox]::Show($message, $title, 'OK', 'Information')
        return
    }
    $form = New-Object System.Windows.Forms.Form
    $form.Text = $title
    $form.StartPosition = 'CenterScreen'
    $form.FormBorderStyle = 'FixedDialog'
    $form.MaximizeBox = $false
    $form.AutoScaleMode = 'Dpi'
    $form.ClientSize = New-Object System.Drawing.Size(440, 192)
    $label = New-Object System.Windows.Forms.Label
    $label.Dock = 'Fill'
    $label.Padding = New-Object System.Windows.Forms.Padding(20)
    $label.Font = New-Object System.Drawing.Font('Segoe UI', 11)
    $label.Text = "Opening your dashboard...`r`n`r`nThe first start downloads the worker software. This can take several minutes.`r`n`r`nClosing this window lets setup continue in the background."
    $progress = New-Object System.Windows.Forms.ProgressBar
    $progress.Dock = 'Bottom'
    $progress.Style = 'Marquee'
    $form.Controls.Add($label)
    $form.Controls.Add($progress)

    # The hidden console is inherited. The desktop ID disables interactive prompts.
    $env:HORDE_WORKER_DESKTOP = $id
    $process = Start-Process -FilePath "$env:SystemRoot\System32\cmd.exe" -WindowStyle Hidden -PassThru `
        -WorkingDirectory $PSScriptRoot -ArgumentList '/d /c runtime.cmd launch web <nul >nul 2>&1'
    $null = $process.Handle
    $timer = New-Object System.Windows.Forms.Timer
    $timer.Interval = 250
    $started = [Diagnostics.Stopwatch]::StartNew()
    $timer.Add_Tick({
        if ($process.HasExited -or (Test-Path -LiteralPath $marker) -or $started.Elapsed.TotalMinutes -ge 30) {
            $form.Close()
        }
    })
    $timer.Start()
    [void]$form.ShowDialog()
    $timer.Dispose()
    $form.Dispose()
    # Closing the progress dialog hides it. Still collect a late error or a
    # request to show the network warning, and clean up the readiness marker.
    while (-not $process.HasExited -and -not (Test-Path -LiteralPath $marker) -and $started.Elapsed.TotalMinutes -lt 30) {
        [void]$process.WaitForExit(500)
    }
    if (-not $process.HasExited -and -not (Test-Path -LiteralPath $marker)) {
        $message = 'Setup is still running in the background. Check your internet connection and available disk space.'
        [void][System.Windows.Forms.MessageBox]::Show($message, $title, 'OK', 'Information')
        while (-not $process.HasExited -and -not (Test-Path -LiteralPath $marker)) {
            [void]$process.WaitForExit(1000)
        }
    }
    if (-not (Test-Path -LiteralPath $marker)) {
        $message = 'Setup stopped before the dashboard opened. Check your internet connection and available disk space, then open AI Horde Worker again.'
        if ($process.ExitCode) { $message += " (Exit code $($process.ExitCode))" }
        $message += "`r`n`r`nFor more details, run horde-worker.cmd from a terminal in $PSScriptRoot."
        [void][System.Windows.Forms.MessageBox]::Show($message, $title, 'OK', 'Error')
        return
    }
    $result = Get-Content -LiteralPath $marker -Raw
    if ($result -eq 'console') {
        Start-ConsoleDashboard
    } elseif ($result -ne 'opened') {
        [void][System.Windows.Forms.MessageBox]::Show($result, $title, 'OK', 'Information')
    }
} catch {
    $message = "The dashboard could not open. $($_.Exception.Message)`r`n`r`nFor more details, run horde-worker.cmd from a terminal in $PSScriptRoot."
    [void][System.Windows.Forms.MessageBox]::Show($message, $title, 'OK', 'Error')
    exit 1
} finally {
    if ($null -ne $startupLock) { $startupLock.Dispose() }
    if (Test-Path -LiteralPath $marker) { Remove-Item -LiteralPath $marker }
}
