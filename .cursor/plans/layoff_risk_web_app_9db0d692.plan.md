---
name: Layoff Risk Web App
overview: "Mövcud PyTorch layoff risk modelini (46 feature → 3 sinif MLP) ətrafında modulyar, SOLID-prinsiplərinə uyğun FastAPI veb tətbiqi qurulacaq: hacker temalı, gözü yormayan UI, JSONL loglama və production-ready təhlükəsizlik."
todos:
  - id: phase0-metadata
    content: Təlim kodundan feature schema, class labels, preprocessing export → model/metadata.json (+ scaler/encoder faylları)
    status: completed
  - id: scaffold-core
    content: app/ qovluq strukturu, settings, core interfaces, exceptions, bootstrap DI
    status: completed
  - id: ml-layer
    content: LayoffRiskMLP, loader, preprocessor pipeline, TorchPredictor + smoke test
    status: completed
  - id: api-security-logging
    content: FastAPI routes, middleware (security, rate limit, correlation), JSONL loggers, exception handlers
    status: completed
  - id: frontend-hacker-ui
    content: templates/index.html + static CSS/JS — göz dostu hacker tema, dinamik form, nəticə paneli
    status: completed
  - id: tests-docs
    content: Unit/integration testlər, requirements.txt, .env.example, README
    status: completed
isProject: false
---

# Layoff Risk — FastAPI Veb Tətbiqi Planı

## Mövcud vəziyyət

Proyekt hal-hazırda **yalnız model checkpoint**-indən ibarətdir:

| Parametr | Dəyər |
|----------|-------|
| Fayl | [`model/best_layoff_risk_model.pth`](d:\PythonProject\AIMODEL\impact-jobs-layoff-risk\model\best_layoff_risk_model.pth) |
| Format | `state_dict` (metadata yoxdur) |
| Giriş | **46** numeric feature |
| Arxitektura | `Linear(46→128) → BatchNorm → ReLU → Linear(128→64) → BatchNorm → ReLU → Linear(64→3)` |
| Çıxış | **3 sinif** (softmax ehtimal) |

Təlim kodu/notebook repoda yoxdur; siz **paylaşacaqsınız** — bu, feature adları, preprocessing və sinif etiketlərinin mənbəyidir.

Autentifikasiya: **açıq demo** (login yox), lakin rate limit + security middleware tələb olunur.

---

## Arxitektura (SOLID / genişlənə bilən)

```mermaid
flowchart TB
    subgraph web [Web Layer]
        UI[static + templates]
        Routes[FastAPI routers]
    end
    subgraph core [Core - interfaces only]
        IPredictor[IPredictor]
        IPreprocessor[IPreprocessor]
        ILogger[IJsonlLogger]
    end
    subgraph infra [Infrastructure]
        TorchModel[LayoffRiskMLP]
        FeaturePipeline[FeaturePreprocessor]
        JsonlLogger[JsonlLogger]
        SecurityMW[SecurityMiddleware]
    end
    UI --> Routes
    Routes --> IPredictor
    IPredictor --> TorchModel
    TorchModel --> IPreprocessor
    IPreprocessor --> FeaturePipeline
    Routes --> ILogger
    SecurityMW --> Routes
```

**Prinsiplər:**

- **S** — hər modul bir məsuliyyət (predict, preprocess, log, security ayrı)
- **O** — yeni endpoint/feature = yeni router/plugin; core interface dəyişmir
- **L** — `IPredictor` implementasiyaları bir-birini əvəz edə bilər (mock, v2 model)
- **I** — kiçik, məqsədli protokollar (`Protocol` / `ABC`)
- **D** — FastAPI `Depends()` ilə DI; konkret siniflər yalnız `bootstrap.py`-də qoşulur

---

## Qovluq strukturu

```
impact-jobs-layoff-risk/
├── app/
│   ├── main.py                 # FastAPI factory, lifespan
│   ├── bootstrap.py            # DI wiring (yeganə "composition root")
│   ├── config/
│   │   └── settings.py         # pydantic-settings (.env)
│   ├── core/
│   │   ├── interfaces/           # Protocol ABC-lər
│   │   ├── exceptions.py         # domain xətalar
│   │   └── schemas/              # Pydantic request/response
│   ├── infrastructure/
│   │   ├── ml/
│   │   │   ├── model.py          # LayoffRiskMLP nn.Module
│   │   │   ├── loader.py         # checkpoint yükləmə
│   │   │   └── predictor.py      # IPredictor impl
│   │   ├── preprocessing/
│   │   │   └── pipeline.py       # scaler/encoding (təlim kodundan)
│   │   └── logging/
│   │       └── jsonl_logger.py   # app/audit/error.jsonl
│   ├── api/
│   │   ├── middleware/
│   │   │   ├── correlation.py    # X-Request-ID
│   │   │   ├── security.py       # headers, size limit
│   │   │   └── rate_limit.py     # slowapi / in-memory
│   │   ├── exception_handlers.py
│   │   └── v1/
│   │       ├── router.py
│   │       └── predict.py        # POST /api/v1/predict
│   └── web/
│       └── routes.py             # GET / — HTML səhifə
├── model/
│   ├── best_layoff_risk_model.pth
│   └── metadata.json             # feature_names, class_labels (təlim kodundan export)
├── static/
│   ├── css/theme.css             # hacker, göz dostu
│   └── js/app.js                 # form → API
├── templates/
│   └── index.html
├── logs/                         # .gitignore
├── tests/
├── requirements.txt
├── .env.example
└── README.md
```

Gələcək əlavələr (məs. `/api/v1/batch`, Telegram bildirişi, DB) → yalnız `app/api/v1/` altında **yeni fayl** + `router.py`-də include; core interface toxunulmaz.

---

## Faza 0: Model kontraktı (sizin paylaşdığınız təlim kodu)

**Bloker addım** — implementasiyadan əvvəl:

1. Təlim notebook/kodundan export:
   - 46 feature adı + tip (float, int, kateqorik)
   - Preprocessing (StandardScaler, OneHot, missing value)
   - 3 sinif etiketi (məs. `Low / Medium / High`)
   - `model/metadata.json` + lazımsa `scaler.pkl` / `encoders.pkl`
2. [`app/infrastructure/ml/model.py`](app/infrastructure/ml/model.py)-də checkpoint ilə uyğun `LayoffRiskMLP` sinifi (layer indeksləri: 0,1,4,5,8)
3. Smoke test: nümunə vektor → `torch.load` + forward → 3 logits

---

## Backend (FastAPI)

### API endpoint-lər

| Method | Path | Məqsəd |
|--------|------|--------|
| GET | `/` | Ana səhifə (Jinja2 template) |
| GET | `/health` | Liveness (model yüklənib?) |
| GET | `/api/v1/schema` | Feature siyahısı (UI formu dinamik doldurmaq üçün) |
| POST | `/api/v1/predict` | JSON input → risk proqnozu |

**Response nümunəsi:**

```json
{
  "request_id": "uuid",
  "prediction": { "class": "High", "confidence": 0.87 },
  "probabilities": { "Low": 0.05, "Medium": 0.08, "High": 0.87 }
}
```

### Təhlükəsizlik (açıq demo üçün)

- **Security headers**: `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Content-Security-Policy` (strict, inline script yalnız static)
- **Rate limiting**: IP başına (məs. 30 req/dəq) — `slowapi`
- **Request size limit**: max body (məs. 64KB)
- **Input validation**: Pydantic — tip, range, NaN yoxlaması
- **CORS**: production-da yalnız öz origin
- **Heç vaxt**: stack trace client-ə; model path/env secret logda maskalanır
- **Correlation ID**: hər request `X-Request-ID` (client və ya server generate)

### Xəta idarəetməsi + JSONL loglama

3 ayrı fayl (sizin [`LogoFinanceBot`](d:\PythonProject\PythonProject\LogoFinanceBot\app\utils\logger.py) nümunəsinə yaxın):

| Logger | Fayl | Məzmun |
|--------|------|--------|
| `app` | `logs/app.jsonl` | request/response metadata, latency |
| `audit` | `logs/audit.jsonl` | predict hadisələri (PII mask) |
| `error` | `logs/error.jsonl` | exception + correlation_id |

Hər sətir: `timestamp`, `level`, `correlation_id`, `event`, `message`, `context`, `exception?`

Global exception handler → strukturlaşdırılmış JSON cavab + `error.jsonl`.

---

## Frontend (hacker tema, göz dostu)

**Dizayn prinsipləri** (göz yormamaq):

- Fon: `#0d1117` / `#161b22` (pure black deyil)
- Mətn: `#c9d1d9` (soft gray-green), accent: `#3fb950` / `#58a6ff` (mat neon)
- Font: `JetBrains Mono` + `Inter` (oxunaqlı ölçü: 16px base, 1.6 line-height)
- Animasiya: minimal (yalnız typing cursor, progress bar); `prefers-reduced-motion` dəstəyi
- Kontrast: WCAG AA; uzun sessiya üçün dark mode default, optional light toggle

**UI komponentləri:**

- Terminal-style header (`> LAYOFF_RISK_SCANNER v1.0`)
- Dinamik form: `/api/v1/schema`-dan field-lər
- Nəticə paneli: sinif + confidence bar + probability breakdown
- Loading/error state-lər (API xətalarını user-friendly mesaj)

Vanilla HTML/CSS/JS — framework yox (sadə, asan genişlənmə).

---

## Asılılıqlar

[`requirements.txt`](requirements.txt) (təxmini):

```
fastapi>=0.115
uvicorn[standard]>=0.32
pydantic-settings>=2.0
python-dotenv>=1.0
jinja2>=3.1
torch>=2.0
numpy>=1.26
scikit-learn>=1.4   # əgər scaler istifadə olunursa
slowapi>=0.1
```

Python 3.14 ilə torch uyğunluğu yoxlanılacaq; lazım olsa 3.11/3.12 venv tövsiyə olunacaq.

---

## Test planı

- Unit: preprocessor, model forward shape, exception handler
- Integration: `TestClient` ilə `/predict` happy path + invalid input
- Manual: brauzerdə form submit, rate limit trigger, log faylları yoxlanması

---

## İcra ardıcıllığı

1. **Siz təlim kodunu paylaşın** → metadata export + preprocessing port
2. Scaffold + config + DI bootstrap
3. ML layer (model, loader, predictor)
4. API + middleware + JSONL logging
5. Frontend (hacker theme)
6. Test + README + `.env.example`

---

## Risklər və mitiqasiya

| Risk | Həll |
|------|------|
| Feature schema naməlum | Faza 0 bloker; siz kod paylaşacaqsınız |
| Preprocessor olmadan səhv proqnoz | Təlim kodundan 1:1 port + golden test vektor |
| Python 3.14 + torch | Versiya yoxlaması; pin edilmiş requirements |
| Gələcək feature creep | Plugin router + interface; Open/Closed |
