<#
.SYNOPSIS
    Versi LEBIH MUDAH dari deploy_to_hf.ps1 — pakai HuggingFace CLI alih-alih git push.
    Tidak ada Git Credential Manager popup. Login token sekali, upload pakai 1 perintah.

.DESCRIPTION
    Workflow:
      1. Install huggingface_hub library (sekali saja).
      2. Login dengan Access Token (sekali saja, token disimpan ke ~/.cache).
      3. Verifikasi artefak model ada di project.
      4. Upload semua file deployment langsung ke HF Space (tanpa git/clone).

.PARAMETER HfUsername
    Username HuggingFace Anda. Contoh: aduy123

.PARAMETER HfSpacename
    Nama Space Anda. Default: sleep-quality-predictor

.EXAMPLE
    .\scripts\deploy_to_hf_easy.ps1 -HfUsername aduy123
#>

[CmdletBinding()]
param(
    [string]$HfUsername = '',
    [string]$HfSpacename = 'sleep-quality-predictor'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

# Kalau HfUsername belum diisi, minta interaktif dengan prompt yang jelas
if (-not $HfUsername) {
    Write-Host ""
    Write-Host "==================================================" -ForegroundColor Cyan
    Write-Host "  DEPLOY KE HUGGINGFACE SPACES" -ForegroundColor Cyan
    Write-Host "==================================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Ketik username HuggingFace Anda di bawah ini." -ForegroundColor Yellow
    Write-Host "(Contoh: aduy123 -- BUKAN email)" -ForegroundColor Yellow
    Write-Host ""
    $HfUsername = Read-Host -Prompt "Username HuggingFace"
    if (-not $HfUsername.Trim()) {
        Write-Host ""
        Write-Host "Username kosong. Script dihentikan." -ForegroundColor Red
        Write-Host "Tekan Enter untuk tutup..."
        Read-Host | Out-Null
        exit 1
    }
}
$RepoId = "$HfUsername/$HfSpacename"

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host " Deploy ke HF Space: $RepoId" -ForegroundColor Cyan
Write-Host "==================================================`n" -ForegroundColor Cyan

# ----------------------------------------------------- 1. Install huggingface_hub
Write-Host "[1/4] Cek huggingface_hub library..." -ForegroundColor Yellow
$hfHubCheck = py -3.12 -c "import huggingface_hub; print(huggingface_hub.__version__)" 2>$null
if (-not $hfHubCheck) {
    Write-Host "  Install huggingface_hub..." -ForegroundColor Yellow
    py -3.12 -m pip install --quiet --upgrade "huggingface_hub[cli]"
    Write-Host "  OK - terinstall" -ForegroundColor Green
} else {
    Write-Host "  OK - sudah ada (v$hfHubCheck)" -ForegroundColor Green
}

# ----------------------------------------------------- 2. Login (kalau belum)
# huggingface_hub v1.x mengubah path CLI; kita pakai Python API langsung supaya
# kompatibel dengan semua versi (v0.x dan v1.x).
Write-Host "`n[2/4] Cek login HuggingFace..." -ForegroundColor Yellow
$loginCheckScript = @"
import sys
try:
    from huggingface_hub import whoami
    info = whoami()
    name = info.get('name') if isinstance(info, dict) else None
    print(name if name else 'UNKNOWN')
    sys.exit(0)
except Exception:
    sys.exit(1)
"@
$whoamiResult = $loginCheckScript | py -3.12 - 2>$null
if ($LASTEXITCODE -ne 0 -or -not $whoamiResult) {
    Write-Host "  Belum login." -ForegroundColor Yellow
    Write-Host "  Token Write Anda: https://huggingface.co/settings/tokens" -ForegroundColor Yellow
    Write-Host "  Paste token di prompt berikutnya (karakter tidak akan kelihatan, itu normal)." -ForegroundColor Yellow
    Write-Host ""
    $loginScript = @"
from huggingface_hub import login
import getpass, sys
token = getpass.getpass('Paste token HuggingFace (hf_xxx...) lalu Enter: ').strip()
if not token:
    print('Token kosong.', file=sys.stderr)
    sys.exit(1)
try:
    login(token=token, add_to_git_credential=False)
    print('Login berhasil.')
except Exception as e:
    print(f'Login gagal: {e}', file=sys.stderr)
    sys.exit(1)
"@
    $loginScript | py -3.12 -
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Login gagal" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "  OK - sudah login sebagai: $whoamiResult" -ForegroundColor Green
}

# ----------------------------------------------------- 3. Verifikasi artefak
Write-Host "`n[3/4] Verifikasi artefak model..." -ForegroundColor Yellow
$required = @(
    'Dockerfile', 'start.sh', '.dockerignore', '.gitattributes', 'README.md',
    'requirements.txt',
    'src\preprocess.py', 'src\modeling.py', 'src\inference.py', 'src\__init__.py',
    'api\main.py', 'api\__init__.py',
    'app\streamlit_app.py',
    'models\final_ft_transformer.pt', 'models\final_num_scaler.joblib',
    'models\final_cat_encoder.joblib', 'models\final_info.json',
    'data\processed\_metadata.json'
)
$missing = @()
foreach ($f in $required) {
    if (-not (Test-Path (Join-Path $ProjectRoot $f))) { $missing += $f }
}
if ($missing) {
    Write-Host "  File hilang:" -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "    - $_" -ForegroundColor Red }
    Write-Host "`n  Train model dulu:" -ForegroundColor Yellow
    Write-Host "    py -3.12 -m src.preprocess" -ForegroundColor Yellow
    Write-Host "    py -3.12 -m src.modeling --final" -ForegroundColor Yellow
    exit 1
}
Write-Host "  OK - $($required.Count) file siap upload" -ForegroundColor Green

# ----------------------------------------------------- 4. Upload via HF Hub API
Write-Host "`n[4/4] Upload ke $RepoId ..." -ForegroundColor Yellow
Write-Host "  (Pertama kali bisa 2-5 menit untuk upload model 3.5MB)" -ForegroundColor DarkGray

# Pakai Python supaya bisa atur exclude pattern dengan tepat
$pythonScript = @"
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import HfHubHTTPError
import sys

repo_id = '$RepoId'
project_root = r'$ProjectRoot'
api = HfApi()

# Pastikan Space exists (idempotent — kalau sudah ada, tidak error)
try:
    create_repo(repo_id=repo_id, repo_type='space', space_sdk='docker', exist_ok=True)
    print(f'  Space {repo_id} siap.')
except HfHubHTTPError as e:
    print(f'  Gagal cek Space: {e}', file=sys.stderr)
    sys.exit(1)

# Allow patterns: hanya file yang dibutuhkan
allow_patterns = [
    'Dockerfile', 'start.sh', '.dockerignore', '.gitattributes', 'README.md',
    'requirements.txt',
    'src/*.py',
    'api/*.py',
    'app/*.py',
    'models/final_*',
    'data/processed/_metadata.json',
]
ignore_patterns = [
    '**/__pycache__/**', '**/*.pyc', '**/.ipynb_checkpoints/**',
    '.venv/**', '.git/**', '.dvc/**', '.claude/**',
    'notebooks/**', 'reports/**',
    'data/raw/**', 'data/processed/fold_*/**', 'data/processed/test*.pt', 'data/processed/test_*.joblib',
    'Sleep_health_and_lifestyle_dataset.csv',
]

commit_url = api.upload_folder(
    folder_path=project_root,
    repo_id=repo_id,
    repo_type='space',
    allow_patterns=allow_patterns,
    ignore_patterns=ignore_patterns,
    commit_message='Deploy: FT-Transformer sleep predictor',
)
print(f'  OK - upload selesai: {commit_url}')
"@

$pythonScript | py -3.12 -
if ($LASTEXITCODE -ne 0) {
    Write-Host "Upload gagal" -ForegroundColor Red
    exit 1
}

# ----------------------------------------------------- Selesai
$spaceUrl = "https://huggingface.co/spaces/$RepoId"
Write-Host "`n==================================================" -ForegroundColor Green
Write-Host "  SELESAI" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Green
Write-Host "Space URL : $spaceUrl"                   -ForegroundColor Cyan
Write-Host "Build mulai otomatis. Tunggu ~10 menit." -ForegroundColor Cyan
Write-Host "Cek progress: tab Logs di halaman Space." -ForegroundColor Cyan

Start-Process $spaceUrl
