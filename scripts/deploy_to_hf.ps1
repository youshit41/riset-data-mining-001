<#
.SYNOPSIS
    Menyalin file-file yang diperlukan dari project ini ke folder HuggingFace Space,
    siap untuk `git push`.

.DESCRIPTION
    Script ini:
      1. Verifikasi semua artefak deployment ada di project (model, scaler, dll).
      2. Salin file/folder yang dibutuhkan ke -TargetPath (folder HF Space clone).
      3. Skip file yang tidak relevan untuk serving (.venv, raw data, notebooks, dll).
      4. Setup Git LFS untuk *.pt dan *.joblib di target.
      5. Tampilkan langkah selanjutnya (git add/commit/push).

.PARAMETER TargetPath
    Path ke folder HF Space yang sudah di-clone (mis. C:\dev\hf-space).
    Kalau folder belum ada, script tawarkan untuk clone.

.PARAMETER HfSpaceUrl
    (Opsional) URL HF Space — kalau TargetPath belum ada, script akan clone dari URL ini.
    Contoh: https://huggingface.co/spaces/USERNAME/sleep-quality-predictor

.PARAMETER Force
    Overwrite file yang sudah ada di target tanpa konfirmasi.

.EXAMPLE
    .\scripts\deploy_to_hf.ps1 -TargetPath C:\dev\hf-space

.EXAMPLE
    .\scripts\deploy_to_hf.ps1 -TargetPath C:\dev\hf-space `
        -HfSpaceUrl https://huggingface.co/spaces/myuser/sleep-quality-predictor
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$TargetPath,

    [Parameter(Mandatory = $false)]
    [string]$HfSpaceUrl,

    [switch]$Force
)

$ErrorActionPreference = 'Stop'

# Project root = parent dari folder script ini
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Write-Host "Project root : $ProjectRoot" -ForegroundColor Cyan
Write-Host "Target path  : $TargetPath" -ForegroundColor Cyan

# ----------------------------------------------------- 1. Verifikasi artefak source
$requiredFiles = @(
    'Dockerfile',
    'start.sh',
    '.dockerignore',
    '.gitattributes',
    'README.md',
    'requirements.txt',
    'src\preprocess.py',
    'src\modeling.py',
    'src\inference.py',
    'src\__init__.py',
    'api\main.py',
    'api\__init__.py',
    'app\streamlit_app.py',
    'models\final_ft_transformer.pt',
    'models\final_num_scaler.joblib',
    'models\final_cat_encoder.joblib',
    'models\final_info.json',
    'data\processed\_metadata.json'
)

Write-Host "`n[1/5] Verifikasi artefak source..." -ForegroundColor Yellow
$missing = @()
foreach ($rel in $requiredFiles) {
    $full = Join-Path $ProjectRoot $rel
    if (-not (Test-Path $full)) {
        $missing += $rel
    }
}
if ($missing.Count -gt 0) {
    Write-Host "File yang hilang:" -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    Write-Host "`nKalau model belum ter-train, jalankan dulu:" -ForegroundColor Yellow
    Write-Host "  py -3.12 -m src.preprocess" -ForegroundColor Yellow
    Write-Host "  py -3.12 -m src.modeling --final" -ForegroundColor Yellow
    exit 1
}
Write-Host "  OK - semua file ada ($($requiredFiles.Count) file)" -ForegroundColor Green

# ----------------------------------------------------- 2. Siapkan target
Write-Host "`n[2/5] Siapkan folder target..." -ForegroundColor Yellow
if (-not (Test-Path $TargetPath)) {
    if ($HfSpaceUrl) {
        Write-Host "  Folder belum ada, clone dari $HfSpaceUrl ..." -ForegroundColor Yellow
        git clone $HfSpaceUrl $TargetPath
        if ($LASTEXITCODE -ne 0) { throw "git clone gagal" }
    } else {
        Write-Host "  Folder belum ada dan -HfSpaceUrl tidak diberikan." -ForegroundColor Red
        Write-Host "  Pilihan:" -ForegroundColor Yellow
        Write-Host "    a) Clone dulu manual: git clone <hf-url> $TargetPath" -ForegroundColor Yellow
        Write-Host "    b) Re-run dengan -HfSpaceUrl https://huggingface.co/spaces/USER/SPACE" -ForegroundColor Yellow
        Write-Host "    c) mkdir $TargetPath (kalau tidak pakai git push HF, cuma copy ke folder)" -ForegroundColor Yellow
        exit 1
    }
}
if (-not (Test-Path $TargetPath -PathType Container)) {
    throw "TargetPath '$TargetPath' bukan folder."
}
Write-Host "  OK - target siap: $TargetPath" -ForegroundColor Green

# ----------------------------------------------------- 3. Daftar yang akan disalin
# Format: @{ Source = 'relative\path\or\folder'; Dest = 'relative\path\at\target'; IsDir = $bool }
$copyMap = @(
    @{ Src = 'Dockerfile'                            ; IsDir = $false },
    @{ Src = 'start.sh'                              ; IsDir = $false },
    @{ Src = '.dockerignore'                         ; IsDir = $false },
    @{ Src = '.gitattributes'                        ; IsDir = $false },
    @{ Src = 'README.md'                             ; IsDir = $false },
    @{ Src = 'requirements.txt'                      ; IsDir = $false },
    @{ Src = 'src'                                   ; IsDir = $true  },
    @{ Src = 'api'                                   ; IsDir = $true  },
    @{ Src = 'app'                                   ; IsDir = $true  },
    @{ Src = 'models\final_ft_transformer.pt'        ; IsDir = $false },
    @{ Src = 'models\final_num_scaler.joblib'        ; IsDir = $false },
    @{ Src = 'models\final_cat_encoder.joblib'       ; IsDir = $false },
    @{ Src = 'models\final_info.json'                ; IsDir = $false },
    @{ Src = 'data\processed\_metadata.json'         ; IsDir = $false }
)

# Pattern yang harus di-exclude saat copy folder (notebooks, __pycache__, fold_*, dll)
$excludeDirs = @('__pycache__', '.ipynb_checkpoints', '.pytest_cache', '.mypy_cache')

# ----------------------------------------------------- 4. Copy
Write-Host "`n[3/5] Menyalin file ke target..." -ForegroundColor Yellow
foreach ($item in $copyMap) {
    $srcPath = Join-Path $ProjectRoot $item.Src
    $destPath = Join-Path $TargetPath $item.Src

    if ($item.IsDir) {
        # Pastikan dest parent ada
        $destParent = Split-Path $destPath -Parent
        if (-not (Test-Path $destParent)) { New-Item -ItemType Directory -Force -Path $destParent | Out-Null }

        # Copy folder dengan exclude pattern (Copy-Item native tidak support exclude rekursif yg robust;
        # pakai Get-ChildItem + Copy-Item per-file)
        Get-ChildItem $srcPath -Recurse -File | ForEach-Object {
            $rel = $_.FullName.Substring($srcPath.Length).TrimStart('\','/')
            # Skip kalau path mengandung exclude dir
            $skip = $false
            foreach ($ex in $excludeDirs) {
                if ($rel -like "*\$ex\*" -or $rel -like "$ex\*") { $skip = $true; break }
            }
            if ($skip) { return }

            $targetFile = Join-Path $destPath $rel
            $targetDir = Split-Path $targetFile -Parent
            if (-not (Test-Path $targetDir)) { New-Item -ItemType Directory -Force -Path $targetDir | Out-Null }
            Copy-Item -Path $_.FullName -Destination $targetFile -Force:$Force
        }
        Write-Host "  OK folder  $($item.Src)" -ForegroundColor Green
    } else {
        if (-not (Test-Path $srcPath)) {
            Write-Host "  SKIP (source tidak ada): $($item.Src)" -ForegroundColor DarkYellow
            continue
        }
        $destParent = Split-Path $destPath -Parent
        if (-not (Test-Path $destParent)) { New-Item -ItemType Directory -Force -Path $destParent | Out-Null }
        Copy-Item -Path $srcPath -Destination $destPath -Force:$Force
        Write-Host "  OK file    $($item.Src)" -ForegroundColor Green
    }
}

# Pastikan start.sh punya LF line endings (Copy-Item bisa preserve, tapi double-check)
$startShTarget = Join-Path $TargetPath 'start.sh'
if (Test-Path $startShTarget) {
    $content = [System.IO.File]::ReadAllText($startShTarget) -replace "`r`n", "`n"
    [System.IO.File]::WriteAllText($startShTarget, $content)
    Write-Host "  Normalized start.sh -> LF line endings" -ForegroundColor Green
}

# ----------------------------------------------------- 5. Git LFS setup (kalau folder = git repo)
Write-Host "`n[4/5] Setup Git LFS di target..." -ForegroundColor Yellow
Push-Location $TargetPath
try {
    $isGitRepo = Test-Path (Join-Path $TargetPath '.git')
    if ($isGitRepo) {
        git lfs install --local 2>&1 | Out-Null
        Write-Host "  OK - Git LFS aktif" -ForegroundColor Green
        Write-Host "  (Catatan: .gitattributes sudah memuat *.pt dan *.joblib filter LFS)"
    } else {
        Write-Host "  Target bukan git repo. Skip Git LFS setup." -ForegroundColor DarkYellow
        Write-Host "  Kalau mau push ke HF: cd '$TargetPath' lalu jalankan:" -ForegroundColor DarkYellow
        Write-Host "    git init && git remote add origin <hf-url>" -ForegroundColor DarkYellow
    }
} finally {
    Pop-Location
}

# ----------------------------------------------------- 6. Ringkasan & langkah selanjutnya
Write-Host "`n[5/5] Selesai." -ForegroundColor Green
$copiedCount = (Get-ChildItem $TargetPath -Recurse -File | Measure-Object).Count
Write-Host "`nTotal file di target: $copiedCount" -ForegroundColor Cyan

Write-Host "`nLangkah selanjutnya:" -ForegroundColor Cyan
Write-Host "  cd '$TargetPath'" -ForegroundColor White
Write-Host "  git status                          # Cek apa yang berubah" -ForegroundColor White
Write-Host "  git add ." -ForegroundColor White
Write-Host "  git commit -m 'Initial deployment'" -ForegroundColor White
Write-Host "  git push                            # Push ke HF -> auto build" -ForegroundColor White
Write-Host "`nLihat progress build di tab Logs Space Anda." -ForegroundColor Cyan
