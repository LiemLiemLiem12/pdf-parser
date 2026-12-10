# Tài Liệu Thiết Kế & Kế Hoạch Triển Khai: Module `pdf_parser` (Hexagonal Architecture)

## 1. Mục tiêu & Bối cảnh tích hợp

Tài liệu này mô tả kế hoạch chi tiết để đưa luồng bóc tách CV từ prototype `PDFPARSER` vào dự án `RESUME-MATCHING`, đặt mã nguồn chính tại `RESUME-MATCHING/src/pdf_parser/`.

### Yêu cầu cốt lõi
1. **Tuân thủ Hexagonal Architecture (Ports & Adapters):** Tổ chức đồng nhất với `src/matching_engine/` theo luồng:
   `Driving Adapter` $\rightarrow$ `Inbound Port (Service)` $\rightarrow$ `Domain (Pure Logic & Mapping)` $\rightarrow$ `Outbound Port` $\rightarrow$ `Driven Adapter (PDF/DOCX Extractor, LLM Runtime, Prompt Storage)`.
2. **Tách biệt hạ tầng nặng (Lazy ML & I/O):** Chế độ `mock` là mặc định khi dev/test trên CPU; việc import `pdf_parser` không được tự động import `torch`, khởi tạo CUDA hay tải model checkpoint.
3. **Đầu ra của `pdf_parser` là đầu vào trực tiếp cho `matching_engine`:** Bổ sung tầng ánh xạ chuẩn xác từ `ResumeProfile` (schema bóc tách chi tiết của LLM) sang `CVProfile` (input contract của `matching_engine`), phục vụ trực tiếp cho bước `index` và `match`.

---

## 2. Kiến trúc tổng thể & Luồng dữ liệu End-to-End

### 2.1. Sơ đồ kiến trúc Hexagonal của `pdf_parser` và điểm nối với `matching_engine`

```mermaid
flowchart LR
    subgraph Driving ["1. Driving Adapters"]
        CLI["CLI: python -m pdf_parser (parse, parse-batch, parse-and-index)"]
        API["FastAPI Controller (Mở rộng sau)"]
    end

    subgraph Core ["Application & Domain Core (pdf_parser)"]
        Inbound["2. Inbound Port: ICVParsingService"]
        subgraph Domain ["3. Domain (Pure Logic)"]
            TextProc["TextProcessor"]
            PromptBld["PromptBuilder (v2 - English Output)"]
            OutProc["OutputProcessor"]
            Validator["ResumeValidator (v2 + MatchingProfile)"]
            Mapper["CVProfileMapper (Thin Bridge)"]
        end
        subgraph Outbound ["4. Outbound Ports"]
            DocPort["IDocumentExtractorPort"]
            LLMPort["ILLMGeneratorPort"]
            PromptPort["IPromptRepositoryPort"]
        end
    end

    subgraph Driven ["5. Driven Adapters"]
        Extractor["PyPdfDocxExtractor (pypdf / python-docx)"]
        MockLLM["MockLLMAdapter (CPU/Test)"]
        RealLLM["TransformersLLMAdapter + ModelManager (Qwen2.5 NF4)"]
        PromptStore["FilePromptRepository (resume_extraction_v2.txt)"]
    end

    subgraph Matching ["matching_engine (Hiện có)"]
        IndexSvc["IIndexingService.index_cv(CVProfile)"]
    end

    CLI --> Inbound
    API -.-> Inbound
    Inbound --> Domain
    Inbound --> Outbound
    DocPort -.-> Extractor
    LLMPort -.-> MockLLM
    LLMPort -.-> RealLLM
    PromptPort -.-> PromptStore
    Mapper -->|"CVProfile / JSON Contract"| IndexSvc
```

### 2.2. Luồng xử lý chi tiết (Sequence Flow)

1. **Driving (`CLI` / `API`)** nhận đường dẫn file (`.pdf`, `.docx`) hoặc raw text kèm `cv_id` (tùy chọn).
2. **Inbound Service (`CVParsingService`)** gọi **`IDocumentExtractorPort`** (`PyPdfDocxExtractor`) để kiểm tra chữ ký file, giới hạn dung lượng/số trang/zip-bomb và trích xuất văn bản thô.
3. **Domain (`TextProcessor`)** làm sạch ký tự điều khiển không an toàn nhưng giữ nguyên cấu trúc dòng (`\n`, `\t`, `\f`) và ngôn ngữ gốc.
4. **Domain (`PromptBuilder`)** lấy template từ **`IPromptRepositoryPort`**, đóng gói system instruction + JSON Schema của `ResumeProfile` + `RESUME_TEXT_BEGIN ... RESUME_TEXT_END`.
5. **Inbound Service** gọi **`ILLMGeneratorPort`** (`MockLLMAdapter` hoặc `TransformersLLMAdapter`) để sinh chuỗi JSON.
6. **Domain (`OutputProcessor` & `ResumeValidator`)** parse JSON nghiêm ngặt (chặn duplicate keys, NaN/Infinity, code fence lỗi) và validate schema `ResumeProfile`. Nếu lỗi JSON/schema và còn `retry_cap` (tối đa 1 lần), `PromptBuilder.build_correction()` tạo lượt sửa lỗi và gọi lại LLM.
7. **Domain (`CVProfileMapper`)** chuyển đổi `ResumeProfile` thành dữ liệu chuẩn **`CVProfile`** (khớp với `matching_engine/domain/entities/candidate.py`).
8. **Output** được trả về dưới dạng `ParsedCVOutput` (gồm `resume_profile`, `cv_profile`, `metadata`), xuất ra file JSON/JSONL hoặc truyền thẳng vào `IIndexingService` của `matching_engine`.

---

## 3. Cấu trúc thư mục chi tiết trong `RESUME-MATCHING`

Code chính nằm trong `RESUME-MATCHING/src/pdf_parser/`, đối xứng với `RESUME-MATCHING/src/matching_engine/`:

```text
RESUME-MATCHING/
├── configs/
│   ├── matching.toml                         # [Hiện có] Cấu hình Matching Engine
│   ├── parser.toml                           # [Mới] Cấu hình PDF Parser (mode, limits, retry)
│   └── models.yaml                           # [Từ PDFPARSER] Allowlist model Qwen2.5 (7B/14B/72B NF4)
├── documents/
│   ├── plan.md                               # [Hiện có] Tài liệu kiến trúc Matching Engine
│   └── pdf_parser_plan.md                    # [Tài liệu này] Kế hoạch xây dựng pdf_parser
├── src/
│   ├── matching_engine/                      # [Hiện có] Giữ nguyên không phá vỡ
│   └── pdf_parser/                           # [Mới] Package PDF/DOCX Parser theo Hexagonal
│       ├── __init__.py
│       ├── __main__.py                       # Entrypoint: `python -m pdf_parser ...`
│       ├── container.py                      # Composition Root: `ParserSettings`, `ParserContainer`
│       │
│       ├── driving/                          # [1. DRIVING ADAPTERS]
│       │   ├── __init__.py
│       │   ├── cli/
│       │   │   ├── __init__.py
│       │   │   ├── commands.py               # Commands: `parse`, `parse-batch`, `parse-and-index`
│       │   │   └── presenters.py             # Format output JSON / JSONL / Console summary
│       │   └── api/                          # (Giai đoạn sau) FastAPI endpoints
│       │       └── __init__.py
│       │
│       ├── ports/                            # [2 & 4. PORTS]
│       │   ├── __init__.py
│       │   ├── inbound/                      # [2. INBOUND PORTS - Use Cases]
│       │   │   ├── __init__.py
│       │   │   └── parsing_service.py        # `ICVParsingService`, `CVParsingService`
│       │   └── outbound/                     # [4. OUTBOUND PORTS - Contracts]
│       │       ├── __init__.py
│       │       ├── document_extractor_port.py# `IDocumentExtractorPort`
│       │       ├── llm_generator_port.py     # `ILLMGeneratorPort`, `ChatMessage`, `GenerationResult`
│       │       └── prompt_repository_port.py # `IPromptRepositoryPort`
│       │
│       ├── domain/                           # [3. DOMAIN - Pure Logic, không torch/pypdf/docx]
│       │   ├── __init__.py
│       │   ├── entities/
│       │   │   ├── __init__.py
│       │   │   ├── document.py               # `DocumentText`, `DocumentFormat`
│       │   │   ├── resume_profile.py         # `ResumeProfile` v2.0 + `MatchingProfile` (English output)
│       │   │   ├── parse_result.py           # `ParseResult`, `ParseMetadata`, `GenerationMetadata`
│       │   │   └── matching_bridge.py        # `CVProfilePayload` (contract đầu ra cho matching_engine)
│       │   ├── processing/
│       │   │   ├── __init__.py
│       │   │   ├── text_processor.py         # `TextProcessor` (chuẩn hóa unicode, giữ \n\t\f)
│       │   │   ├── output_processor.py       # `OutputProcessor` (strict JSON parse)
│       │   │   └── prompt_builder.py         # `PromptBuilder` (build prompt & correction turn)
│       │   ├── validation/
│       │   │   ├── __init__.py
│       │   │   └── resume_validator.py       # `ResumeValidator` (strict validation + warnings)
│       │   ├── mapping/
│       │   │   ├── __init__.py
│       │   │   └── cv_profile_mapper.py      # `CVProfileMapper`: `ResumeProfile` -> `CVProfilePayload`
│       │   └── exceptions.py                 # Phân cấp exception của parser
│       │
│       └── driven/                           # [5. DRIVEN ADAPTERS - Infrastructure]
│           ├── __init__.py
│           ├── extractors/
│           │   ├── __init__.py
│           │   └── pypdf_docx_extractor.py   # `PyPdfDocxExtractor` (bounded PDF/DOCX extraction)
│           ├── llm/
│           │   ├── __init__.py
│           │   ├── mock_llm_adapter.py       # `MockLLMAdapter` (deterministic mock)
│           │   ├── transformers_llm_adapter.py # `TransformersLLMAdapter` (serialized GPU generation)
│           │   ├── model_manager.py          # `ModelManager` (NF4 GPU-only lifecycle)
│           │   └── model_config.py           # Đọc & resolve `configs/models.yaml`
│           └── storage/
│               ├── __init__.py
│               ├── file_prompt_repository.py # `FilePromptRepository`
│               └── prompts/
│                   └── resume_extraction_v2.txt # Prompt v2: chuẩn hóa đầu ra tiếng Anh & `matching_profile`
└── tests/
    ├── fakes/                                # Bổ sung FakeDocumentExtractor, FakeLLMGenerator
    ├── unit/                                 # Unit tests cho pdf_parser/domain & driven
    └── integration/                          # Integration test: parse -> CVProfile -> matching_engine
```

---

## 4. Bảng ánh xạ chuyển đổi từ `PDFPARSER` sang `pdf_parser`

| Nguồn (`PDFPARSER/app/...`) | Đích (`RESUME-MATCHING/src/pdf_parser/...`) | Tầng Hexagonal | Ghi chú chuyển đổi |
| :--- | :--- | :--- | :--- |
| `core/exceptions.py` | `domain/exceptions.py` | Domain | Giữ nguyên error codes (`INVALID_DOCUMENT`, `INVALID_JSON`, `RESUME_SCHEMA_VALIDATION_ERROR`, ...), bỏ phụ thuộc HTTP status code ở tầng Domain (chuyển việc map HTTP status sang `driving/api` sau này). |
| `schemas/document_schema.py` | `domain/entities/document.py` | Domain | `DocumentFormat`, `DocumentText`. |
| `schemas/resume_schema.py` | `domain/entities/resume_profile.py` | Domain | `ResumeProfile` v2.0 (`SCHEMA_VERSION = "2.0"`), bổ sung `MatchingProfile` (`EducationLevel` enum & `experience_years >= 0`). |
| `schemas/response_schema.py` | `domain/entities/parse_result.py` | Domain | `ParseResult`, `ParseMetadata`, `GenerationMetadata`, `FirstAttemptStatus`. |
| `processors/text_processor.py` | `domain/processing/text_processor.py` | Domain | Giữ nguyên logic Pure Python (`unicodedata`). |
| `processors/output_processor.py` | `domain/processing/output_processor.py` | Domain | Giữ nguyên strict JSON parser (`_reject_duplicate_keys`, `_reject_non_standard_constant`). |
| `prompts/prompt_builder.py` | `domain/processing/prompt_builder.py` | Domain | Nhận instructions string từ `IPromptRepositoryPort` thay vì đọc file trực tiếp trong Domain. |
| `prompts/resume_extraction_v1.txt` | `driven/storage/prompts/resume_extraction_v2.txt` | Driven | Nạp qua `FilePromptRepository`; cập nhật rule xuất toàn bộ kết quả bằng **tiếng Anh** và sinh block `matching_profile`. |
| `validators/resume_validator.py` | `domain/validation/resume_validator.py` | Domain | Giữ nguyên strict validation + cảnh báo email & thứ tự `start_date > end_date`. |
| *(Mới)* | `domain/mapping/cv_profile_mapper.py` | Domain | Thin Bridge: gắn `cv_id` và chuyển `ResumeProfile.matching_profile` $\rightarrow$ `CVProfilePayload` cho `matching_engine`. |
| `llm/contracts.py` | `ports/outbound/llm_generator_port.py` | Outbound Port | Đổi `Generator(Protocol)` thành `ILLMGeneratorPort(ABC)` (hoặc `Protocol`) đồng nhất với `ITextEncoderPort`. |
| `services/document_service.py` | `ports/outbound/document_extractor_port.py` + `driven/extractors/pypdf_docx_extractor.py` | Outbound Port + Driven | Tách interface `IDocumentExtractorPort` và phần triển khai `pypdf`/`python-docx` + zip-bomb/page/size checks. |
| `services/llm_service.py` (`MockLLMService`) | `driven/llm/mock_llm_adapter.py` | Driven | Deterministic mock phục vụ test/CPU. |
| `services/llm_service.py` (`TransformersLLMService`) | `driven/llm/transformers_llm_adapter.py` | Driven | Serialized GPU generation, context budgeting, VRAM tracking. |
| `llm/model_manager.py`, `model_config.py` | `driven/llm/model_manager.py`, `model_config.py` | Driven | Lazy import `torch`/`transformers`/`bitsandbytes`, GPU-only NF4 check. |
| `services/parsing_service.py` | `ports/inbound/parsing_service.py` | Inbound Port | `ICVParsingService` & `CVParsingService`: điều phối Extract $\rightarrow$ Normalize $\rightarrow$ Prompt $\rightarrow$ LLM (retry $\le 1$) $\rightarrow$ Validate $\rightarrow$ Map sang `CVProfile`. |
| `core/config.py`, `core/dependencies.py` | `container.py` | Composition Root | `ParserSettings` đọc từ `configs/parser.toml` + `.env`, wire `ParserContainer`. |
| `controllers/resume_controller.py` | `driving/cli/commands.py` (hiện tại) & `driving/api/` (sau) | Driving | Giai đoạn hiện tại ưu tiên CLI đồng bộ với `matching_engine`. |

---

## 5. Thiết kế Cầu nối dữ liệu: Phương án A — Single-Pass Extended Schema (`ResumeProfile` v2.0 $\rightarrow$ `CVProfile`)

Thay vì dùng regex/rule cứng trong Python để tính số năm kinh nghiệm hay đoán bằng cấp từ các bố cục CV đa dạng, hệ thống áp dụng **Single-Pass Extended Schema**: gọi LLM Qwen **1 lần duy nhất** để vừa bóc tách hồ sơ chi tiết cho HR/ATS, vừa tự tổng hợp sẵn block `matching_profile` chuẩn hóa bằng **tiếng Anh** cho `matching_engine`.

### 5.1. Schema `ResumeProfile` v2.0 & Ràng buộc kiểu dữ liệu

```python
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

EducationLevel = Literal["High School", "Associate", "Bachelor", "Master", "PhD"]

class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

class MatchingProfile(StrictSchema):
    role_title: str
    skills: list[str]
    experience_years: int | float = Field(ge=0.0)
    education_level: EducationLevel | None
    experience_summary: str

class ResumeProfile(StrictSchema):
    personal_info: PersonalInfo
    summary: str | None
    work_experience: list[WorkExperience]
    education: list[Education]
    skills: list[str]
    certifications: list[str]
    languages: list[str]
    matching_profile: MatchingProfile
```

- **Khớp `ConstraintEvaluator`:** `EducationLevel` dùng đúng 5 nhãn chuẩn của `_EDUCATION_RANKS` trong `matching_engine/domain/scoring/constraint_evaluator.py`.
- **An toàn với `strict=True`:** `experience_years` nhận `int | float` ($\ge 0.0$) để tránh lỗi validation khi Qwen trả về số nguyên (ví dụ `3` thay vì `3.0`).

### 5.2. Quy tắc Prompt (`resume_extraction_v2.txt`) & Yêu cầu đầu ra tiếng Anh

1. **Chuẩn hóa ngôn ngữ đầu ra sang tiếng Anh:**
   - Mọi giá trị văn bản được bóc tách và tổng hợp trong JSON đầu ra (bao gồm `job_title`, `description`, `summary`, `degree`, `major`, và toàn bộ `matching_profile`) đều phải được xuất bằng **tiếng Anh** tự nhiên, chính xác.
   - Giữ nguyên tên riêng (tên ứng viên, tên công ty, tên trường nếu không có tên tiếng Anh chuẩn, tên công nghệ/chứng chỉ như `PostgreSQL`, `AWS`, `IELTS`).
2. **Hướng dẫn riêng cho block `matching_profile`:**
   - `role_title`: Suy luận chức danh chính/gần nhất của ứng viên bằng tiếng Anh (ví dụ: `"Senior Backend Developer"`).
   - `skills`: Danh sách kỹ năng kỹ thuật/chuyên môn được nêu rõ trong CV.
   - `experience_years`: Tổng số năm kinh nghiệm làm việc thực tế ($\ge 0.0$); Qwen tự đọc ngữ cảnh mốc thời gian, **không cộng đúp** các khoảng thời gian làm song song; trả `0.0` nếu chưa có kinh nghiệm.
   - `education_level`: Chọn bậc học cao nhất theo enum `["High School", "Associate", "Bachelor", "Master", "PhD"]`, hoặc `null` nếu không đề cập.
   - `experience_summary`: Tóm tắt súc tích 2–4 câu bằng tiếng Anh về kinh nghiệm, vai trò và thành tựu chính để tối ưu cho `BgeM3EncoderAdapter` và `BgeRerankerAdapter`.

### 5.3. Vai trò của `CVProfileMapper` (Thin Bridge) & Đối chiếu Schema

`CVProfileMapper` không còn logic parse ngày tháng hay đoán bằng cấp bằng regex, chỉ thực hiện ánh xạ xác định:

| Trường của `CVProfile` (`matching_engine`) | Kiểu dữ liệu | Nguồn & Xử lý trong `CVProfileMapper` |
| :--- | :--- | :--- |
| `cv_id` | `str` (không rỗng) | Tham số truyền vào từ caller/CLI, hoặc sinh tự động từ tên file + short hash (`CV_<stem>_<8hex>`). **Không để LLM tự sinh.** |
| `role_title` | `str` | Lấy từ `matching_profile.role_title` (strip whitespace). |
| `skills` | `tuple[str, ...]` | Lấy từ `matching_profile.skills` (loại bỏ chuỗi rỗng và trùng lặp theo thứ tự xuất hiện). `SkillNormalizer` của `matching_engine` chuẩn hóa tiếp theo `skill_taxonomy.json`. |
| `experience_years` | `float >= 0.0` | Ép `float(matching_profile.experience_years)`, làm tròn 1 chữ số thập phân. |
| `education_level` | `str \| None` | Lấy trực tiếp `matching_profile.education_level` (đã được Pydantic validate theo `EducationLevel`). |
| `experience_summary` | `str` | Lấy từ `matching_profile.experience_summary` (tiếng Anh). |

### 5.4. Cách tích hợp với `matching_engine` (Không tạo coupling giữa hai Domain)

- `pdf_parser` **không import** trực tiếp từ `matching_engine.domain` để giữ hai bounded context độc lập.
- Thay vào đó, `CVProfilePayload` trong `pdf_parser` xuất ra dict JSON khớp 100% với `CVProfile.from_dict()` của `matching_engine` (`cv_id`, `role_title`, `skills`, `experience_years`, `education_level`, `experience_summary`).
- **Tích hợp qua CLI / File (Loose Coupling):**
  ```bash
  # Bước 1: Parse PDF/DOCX sang file JSON chuẩn input của matching_engine
  python -m pdf_parser parse --input data/raw_cvs/cv_01.pdf --output data/parsed/cv_01.json --format matching

  # Bước 2: Đưa vào matching_engine để lập chỉ mục & xếp hạng
  python -m matching_engine index --input data/parsed/cv_01.json
  python -m matching_engine match --jd data/jd_sample.json --top-k 10
  ```
- **Tích hợp trực tiếp trong Pipeline (`parse-and-index`):**
  Tại tầng ứng dụng / CLI hoặc script điều phối, gọi `CVParsingService.parse_file(...)` $\rightarrow$ lấy `result.matching_profile.to_dict()` $\rightarrow$ truyền vào `CVProfile.from_dict(...)` $\rightarrow$ gọi `MatchingContainer.indexing_service.index_cv(...)`.

---

## 6. Cấu hình & Quản lý Dependencies

### 6.1. File cấu hình `configs/parser.toml`
Thiết kế đồng bộ với `configs/matching.toml`:

```toml
[inference]
# "mock" (CPU/test mặc định) hoặc "transformers" (GPU với Qwen2.5)
mode = "mock"
model_alias = "mock"          # "mock" | "qwen7b" | "qwen14b" | "qwen72b"
model_revision = "main"
quantization = "none"         # "none" | "nf4-4bit"
models_config_path = "configs/models.yaml"

[limits]
input_max_chars = 50000
context_window_tokens = 4096
max_new_tokens = 1536
retry_cap = 1
max_file_size_bytes = 10485760       # 10 MB
max_pdf_pages = 30
max_decompressed_size_bytes = 52428800 # 50 MB

[prompts]
version = "v2"
```

### 6.2. Cập nhật `RESUME-MATCHING/pyproject.toml`
- Giữ dependencies lõi của `matching_engine` nhẹ, bổ sung optional group cho `pdf_parser`:
  - `parser = ["pypdf>=4.0.0,<6.0.0", "python-docx>=1.1.0,<2.0.0", "pydantic>=2.7.0,<3.0.0", "pydantic-settings>=2.2.0,<3.0.0", "pyyaml>=6.0,<7.0"]`
  - `parser-ml = ["transformers>=4.45.0", "accelerate>=0.34.0", "bitsandbytes>=0.43.0"]` (dùng trên môi trường GPU/Colab cùng `torch` trong `ml`).
- Thêm CLI entrypoint:
  ```toml
  [project.scripts]
  matching-engine = "matching_engine.driving.cli.commands:main"
  pdf-parser = "pdf_parser.driving.cli.commands:main"
  ```

---

## 7. Kế hoạch triển khai theo từng giai đoạn (Roadmap)

### Giai đoạn 1: Domain Core & Data Bridge (`src/pdf_parser/domain/`)
- [ ] Khởi tạo `exceptions.py`, các entities (`document.py`, `resume_profile.py` v2.0 với `MatchingProfile`, `parse_result.py`, `matching_bridge.py`).
- [ ] Port `TextProcessor`, `OutputProcessor`, `PromptBuilder`, `ResumeValidator` từ `PDFPARSER`.
- [ ] Xây dựng `CVProfileMapper` (Thin Bridge: gắn `cv_id`, chuẩn hóa kiểu và đóng gói `CVProfilePayload` từ `matching_profile`).
- [ ] Viết Unit Tests thuần CPU cho toàn bộ `domain/` (bao gồm test enum `EducationLevel`, `experience_years >= 0`, và `CVProfileMapper`).

### Giai đoạn 2: Outbound Ports & Driven Adapters (`ports/outbound/`, `driven/`)
- [ ] Định nghĩa `IDocumentExtractorPort`, `ILLMGeneratorPort`, `IPromptRepositoryPort`.
- [ ] Triển khai `PyPdfDocxExtractor` (PDF/DOCX signature validation, bounded limits, zip-bomb check).
- [ ] Triển khai `MockLLMAdapter` (cập nhật fixture v2 có `matching_profile` tiếng Anh), `TransformersLLMAdapter`, `ModelManager`, `model_config.py`, `FilePromptRepository`.
- [ ] Copy `configs/models.yaml` và tạo `resume_extraction_v2.txt` (ép đầu ra tiếng Anh & sinh `matching_profile`).
- [ ] Viết Unit Tests với file PDF/DOCX synthetic và `FakeLLMGenerator`.

### Giai đoạn 3: Inbound Service, Composition Root & CLI (`ports/inbound/`, `container.py`, `driving/cli/`)
- [ ] Xây dựng `ICVParsingService` & `CVParsingService` (hỗ trợ `parse_text`, `parse_file`, `parse_batch`).
- [ ] Xây dựng `ParserSettings` (`configs/parser.toml` + env override) và `ParserContainer` tại `container.py`.
- [ ] Xây dựng CLI (`python -m pdf_parser parse`, `parse-batch`, `parse-and-index`).
- [ ] Viết Integration Tests: Parse PDF synthetic (mock mode) $\rightarrow$ xuất `CVProfile` $\rightarrow$ chạy `IndexingService` & `MatchingService` của `matching_engine` (với `HashingEncoderAdapter` / `FakeEncoder`).

### Giai đoạn 4: Kiểm thử thực tế trên GPU & Chuẩn bị API (Tùy chọn)
- [ ] Chạy kiểm thử với `TransformersLLMAdapter` (Qwen2.5-7B NF4) trên Colab/GPU.
- [ ] Đánh giá chất lượng `CVProfile` đầu ra khi chạy end-to-end với `BgeM3EncoderAdapter` và `BgeRerankerAdapter` trên tập CV thực tế.
- [ ] (Khi lên service) Bổ sung FastAPI Controller vào `driving/api/` gọi chung vào `ICVParsingService` và `IMatchingService`.
