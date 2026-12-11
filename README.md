# EDGECAUSE-ID

**Cross-Stage Fault Identifiability in Edge-AI Inference Pipelines**  
*Central India Hackathon 4.0 — Theme 3: Semiconductors, Embedded Intelligence, Edge Computing & Cyber-Physical Systems*

**Core Research Question:**  
> What minimum internal instrumentation is required to distinguish different faults occurring across an Edge-AI inference pipeline?

---

## Status & Scientific Honesty

- **IMPLEMENTED:** FastAPI + SQLAlchemy + SQLite backend, Argon2id authentication, server-side hashed opaque sessions, CSRF & RBAC (`ADMIN`, `RESEARCHER`, `VIEWER`), audit logging, UCI HAPT / offline 6-axis IMU loader with subject-ID leak-resistant splits, PyTorch `ActivityCNN1D` training & SHA-256 checkpoint verification, 4-stage trace observability (`L0`–`L3`), blind diagnosis (`RULE_BASED`, `RANDOM_FOREST`, `INSTRUMENTATION_AWARE` with abstention), matched cross-stage fault-pair test, instrumentation ablation, counterfactual replay, CSV/JSON export, and responsive Jinja2 UI.
- **SIMULATED:** Controlled software-level fault injection across Sensor, Preprocessing, Model, and Runtime stages.
- **NOT YET VALIDATED:** Physical microcontroller execution, voltage/EM fault injection, and industrial machine fault datasets.
- **FUTURE:** ESP32/STM32 hardware-in-the-loop integration and field validation.

---

## Installation & Quick Start (Windows / Python 3.12)

```powershell
cd "D:\ppt for cih\EDGECAUSE-ID"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 1. Bootstrap Administrator Account (No Hardcoded Credentials)

```powershell
$env:EDGECAUSE_ADMIN_USERNAME="admin"
$env:EDGECAUSE_ADMIN_EMAIL="admin@edgecause.local"
$env:EDGECAUSE_ADMIN_PASSWORD="YourStrong#Password123"
python scripts/bootstrap_admin.py
```

### 2. Initialize Dataset & Train Baseline 1D CNN (Optional CLI Preload)

```powershell
python scripts/download_dataset.py
python scripts/train_model.py
```

### 3. Launch Local Server

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Production deployment (behind TLS reverse proxy with `EDGECAUSE_HTTPS_ONLY=true`):

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2
```

---

## Security Architecture & Known Limitations

- **Password Hashing:** Argon2id (`argon2-cffi`) with password-strength policy.
- **Sessions:** Cryptographically random opaque tokens stored only as SHA-256 hashes in SQLite; `HttpOnly`, `SameSite=Lax` cookies; `Secure` enabled when `EDGECAUSE_HTTPS_ONLY=true`; server-side expiration and revocation.
- **CSRF & Headers:** Server-validated `X-CSRF-Token` for state-changing requests, strict `Content-Security-Policy` (`script-src 'self'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`.
- **RBAC & Data Isolation:** Backend-enforced `ADMIN`, `RESEARCHER`, `VIEWER` roles; evaluator-only `fault_injections` table is never queried by the diagnostic engine.
- **Limitations:** This research prototype has not undergone third-party penetration testing or enterprise security certification.

---

## Running Automated Tests

```powershell
pytest -v
```
