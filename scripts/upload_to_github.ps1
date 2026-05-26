<#
.SYNOPSIS
    Upload project ini ke GitHub dengan satu perintah. Pakai GitHub CLI (gh)
    untuk autentikasi (browser-based login, tanpa perlu kelola token manual).

.DESCRIPTION
    Workflow:
      1. Install GitHub CLI (gh) kalau belum ada (via winget).
      2. Login interaktif ke GitHub via browser (sekali saja).
      3. Init git repo lokal kalau belum.
      4. Setup Git LFS untuk file model (*.pt, *.joblib).
      5. git add + commit semua file.
      6. Buat GitHub repo + push (dalam satu perintah `gh repo create`).

.PARAMETER RepoName
    Nama repository GitHub. Default: nama folder project (dengan dash).

.PARAMETER Private
    Buat repo private (default public).

.EXAMPLE
    .\scripts\upload_to_github.ps1
    .\scripts\upload_to_github.ps1 -RepoName sleep-quality-predictor -Private
#>

[CmdletBinding()]
param(
    [string]$RepoName = '',
    [switch]$Private
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $ProjectRoot

# Helper: jalankan native command tanpa membuat PS ngamuk gara-gara stderr non-zero exit.
# Return $true kalau exit code 0, $false kalau bukan. Stdout & stderr di-discard.
function Invoke-Native {
    param([scriptblock]$Cmd)
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Cmd 2>&1 | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevEAP
    }
}

# Default repo name: dari folder, ganti spasi & dot dgn dash, lowercase
if (-not $RepoName) {
    $folder = Split-Path $ProjectRoot -Leaf
    $RepoName = ($folder -replace '[^a-zA-Z0-9-]', '-' -replace '-+', '-').Trim('-').ToLower()
}

Write-Host ""
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  UPLOAD PROJECT KE GITHUB" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "Project root : $ProjectRoot" -ForegroundColor Cyan
Write-Host "Repo name    : $RepoName" -ForegroundColor Cyan
Write-Host "Visibility   : $(if ($Private) { 'private' } else { 'public' })" -ForegroundColor Cyan
Write-Host ""

# ----------------------------------------------------- 1. Install gh
Write-Host "[1/6] Cek GitHub CLI (gh)..." -ForegroundColor Yellow
$ghCmd = Get-Command gh -ErrorAction SilentlyContinue
if (-not $ghCmd) {
    Write-Host "  gh belum terinstall. Install via winget (butuh sekitar 1 menit)..." -ForegroundColor Yellow
    winget install --id GitHub.cli --silent --accept-source-agreements --accept-package-agreements
    # Refresh PATH supaya gh langsung bisa dipanggil di session ini
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $ghCmd = Get-Command gh -ErrorAction SilentlyContinue
    if (-not $ghCmd) {
        Write-Host "  Install gagal otomatis. Tutup script ini, restart PowerShell, lalu jalankan ulang." -ForegroundColor Red
        Pop-Location; exit 1
    }
    Write-Host "  OK - gh terinstall" -ForegroundColor Green
} else {
    Write-Host "  OK - sudah terinstall ($($ghCmd.Source))" -ForegroundColor Green
}

# ----------------------------------------------------- 2. Login gh
Write-Host "`n[2/6] Cek login GitHub..." -ForegroundColor Yellow
$isLoggedIn = Invoke-Native { gh auth status }
if (-not $isLoggedIn) {
    Write-Host "  Belum login. Ikuti instruksi di bawah ini:" -ForegroundColor Yellow
    Write-Host "    1. Tekan Enter saat ditanya 'preferred protocol' (pilih HTTPS)" -ForegroundColor Yellow
    Write-Host "    2. Ketik Y saat ditanya 'Authenticate Git'" -ForegroundColor Yellow
    Write-Host "    3. Pilih 'Login with a web browser'" -ForegroundColor Yellow
    Write-Host "    4. Catat kode 8-karakter yang muncul" -ForegroundColor Yellow
    Write-Host "    5. Tekan Enter -> browser terbuka -> paste kode -> Authorize" -ForegroundColor Yellow
    Write-Host ""
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & gh auth login --web --git-protocol https --hostname github.com
    $loginExit = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP
    if ($loginExit -ne 0) {
        Write-Host "Login gagal (exit $loginExit)" -ForegroundColor Red
        Pop-Location; exit 1
    }
    Write-Host "  OK - login berhasil" -ForegroundColor Green
} else {
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $userInfo = (& gh api user --jq '.login' 2>$null) | Select-Object -First 1
    $ErrorActionPreference = $prevEAP
    Write-Host "  OK - sudah login sebagai: $userInfo" -ForegroundColor Green
}

# ----------------------------------------------------- 3. Set git identity (kalau belum)
Write-Host "`n[3/6] Set git identity..." -ForegroundColor Yellow
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$gitEmail = (git config --global user.email 2>$null) | Select-Object -First 1
$gitName  = (git config --global user.name 2>$null)  | Select-Object -First 1
if (-not $gitEmail -or -not $gitName) {
    $ghUser  = (& gh api user --jq '.login' 2>$null) | Select-Object -First 1
    $ghEmail = (& gh api user --jq '.email' 2>$null) | Select-Object -First 1
    if (-not $ghEmail -or $ghEmail -eq 'null' -or $ghEmail -eq '') {
        $ghEmail = "$ghUser@users.noreply.github.com"
    }
    if (-not $gitEmail) { git config --global user.email $ghEmail | Out-Null }
    if (-not $gitName)  { git config --global user.name  $ghUser  | Out-Null }
    Write-Host "  Git identity di-set: $ghUser <$ghEmail>" -ForegroundColor Green
} else {
    Write-Host "  OK - sudah ter-set: $gitName <$gitEmail>" -ForegroundColor Green
}
$ErrorActionPreference = $prevEAP

# ----------------------------------------------------- 4. Init git repo (kalau belum)
Write-Host "`n[4/6] Init git repo lokal..." -ForegroundColor Yellow
if (-not (Test-Path (Join-Path $ProjectRoot '.git'))) {
    git init -b main 2>&1 | Out-Null
    Write-Host "  OK - git repo baru di-init (branch: main)" -ForegroundColor Green
} else {
    Write-Host "  OK - sudah ada .git folder" -ForegroundColor Green
}

# ----------------------------------------------------- 5. Setup Git LFS untuk model
Write-Host "`n[5/6] Setup Git LFS untuk *.pt dan *.joblib..." -ForegroundColor Yellow
git lfs install --local 2>&1 | Out-Null
# .gitattributes sudah berisi LFS rules dari deployment, tapi pastikan
$gitattributes = Join-Path $ProjectRoot '.gitattributes'
if (-not (Test-Path $gitattributes)) {
    @"
*.pt filter=lfs diff=lfs merge=lfs -text
*.joblib filter=lfs diff=lfs merge=lfs -text
*.bin filter=lfs diff=lfs merge=lfs -text
*.sh text eol=lf
Dockerfile text eol=lf
"@ | Set-Content -Path $gitattributes -Encoding utf8
}
Write-Host "  OK" -ForegroundColor Green

# ----------------------------------------------------- 6. Add + Commit + Push
Write-Host "`n[6/6] Stage + Commit + Buat repo GitHub + Push..." -ForegroundColor Yellow

$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'

git add . 2>&1 | Out-Null
$staged = git diff --cached --name-only 2>$null
if (-not $staged) {
    Write-Host "  Tidak ada perubahan untuk di-commit." -ForegroundColor DarkYellow
} else {
    $fileCount = ($staged | Measure-Object).Count
    Write-Host "  Staging $fileCount file..." -ForegroundColor DarkGray
    $hasCommit = git rev-parse HEAD 2>$null
    if (-not $hasCommit) {
        git commit -m "Initial commit: Sleep Quality Predictor with FT-Transformer" --quiet 2>&1 | Out-Null
        Write-Host "  Commit awal dibuat ($fileCount file)" -ForegroundColor Green
    } else {
        git commit -m "Update project files" --quiet 2>&1 | Out-Null
        Write-Host "  Commit update dibuat" -ForegroundColor Green
    }
}

# Cek apakah remote sudah ada
$existingRemote = (git remote get-url origin 2>$null) | Select-Object -First 1
if ($existingRemote) {
    Write-Host "  Remote 'origin' sudah ada: $existingRemote" -ForegroundColor DarkGray
    Write-Host "  Push ke remote yang sudah ada..." -ForegroundColor Yellow
    git push -u origin main 2>&1 | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Push gagal (exit $LASTEXITCODE)" -ForegroundColor Red
        $ErrorActionPreference = $prevEAP; Pop-Location; exit 1
    }
} else {
    Write-Host "  Buat repo GitHub baru + push..." -ForegroundColor Yellow
    $visFlag = if ($Private) { '--private' } else { '--public' }
    & gh repo create $RepoName $visFlag --source=. --remote=origin --push --description "Sleep quality prediction with FT-Transformer (FastAPI + Streamlit)" 2>&1 | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  gh repo create gagal (exit $LASTEXITCODE)." -ForegroundColor Red
        Write-Host "  Mungkin repo dgn nama '$RepoName' sudah ada." -ForegroundColor Yellow
        Write-Host "  Coba: .\scripts\upload_to_github.ps1 -RepoName nama-lain" -ForegroundColor Yellow
        $ErrorActionPreference = $prevEAP; Pop-Location; exit 1
    }
}

# ----------------------------------------------------- Selesai
$userInfo = (& gh api user --jq '.login' 2>$null) | Select-Object -First 1
$ErrorActionPreference = $prevEAP
$repoUrl = "https://github.com/$userInfo/$RepoName"
Write-Host "`n==================================================" -ForegroundColor Green
Write-Host "  SELESAI" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Green
Write-Host "Repo URL : $repoUrl" -ForegroundColor Cyan
Write-Host ""
Start-Process $repoUrl
Pop-Location
