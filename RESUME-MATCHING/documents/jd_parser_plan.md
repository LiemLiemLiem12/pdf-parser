# Tài Liệu Thiết Kế & Kế Hoạch Triển Khai: Module `jd_parser` (Hexagonal Architecture)

## 1. Mục tiêu & Bối cảnh tích hợp

Tài liệu này mô tả thiết kế và kế hoạch triển khai module **`jd_parser`** tại `RESUME-MATCHING/src/jd_parser/`, dùng để trích xuất Job Description (JD) từ file hoặc chuỗi **Markdown (`.md`) / HTML (`.html`)** thành dữ liệu có cấu trúc khớp trực tiếp với đầu vào `JobDescription` của `matching_engine`.

### Yêu cầu cốt lõi
1. **Tuân thủ Hexagonal Architecture (Ports & Adapters):** Tổ chức đồng nhất với `src/pdf_parser/` và `src/matching_engine/` theo luồng:
   `Driving Adapter (CLI / API)` $\rightarrow$ `Inbound Port (IJDExtractionService)` $\rightarrow$ `Domain (Pure Logic, Validation, Normalization, Mapping)` $\rightarrow$ `Outbound Port` $\rightarrow$ `Driven Adapter (Markdown/HTML Extractor, LLM Runtime, Prompt & Taxonomy Storage)`.
2. **Độc lập hoàn toàn với `pdf_parser`:** `src/jd_parser/` sở hữu đầy đủ bộ Driven Adapters riêng (bao gồm `driven/llm/` với `MockJDLLMAdapter`, `TransformersLLMAdapter`, `VLLMLLMAdapter`, `ModelManager`, `model_config.py`), không import chéo từ `pdf_parser`. Dùng chung file cấu hình model `configs/models.yaml` và từ điển `data/skill_taxonomy.json`.
3. **Tách biệt hạ tầng nặng (Lazy ML & I/O):** Chế độ `mock` hỗ trợ dev/test tức thì trên CPU; việc import `jd_parser` không tự động import `torch`, `transformers`, `vllm` hay tải model checkpoint.
4. **Đầu ra khớp trực tiếp hợp đồng `matching_engine.JobDescription`:** Ánh xạ chuẩn xác từ `JDProfile` (schema bóc tách chi tiết của LLM) sang `JobDescriptionPayload` (tương thích 100% với `JobDescription.from_dict()`), đồng bộ không gian ngữ nghĩa tiếng Anh canonical với `pdf_parser` khi đưa vào `BAAI/bge-m3` và `BAAI/bge-reranker-v2-m3`.

---

## 2. Kiến trúc tổng thể & Luồng dữ liệu End-to-End

### 2.1. Sơ đồ kiến trúc Hexagonal của `jd_parser` và điểm nối với `matching_engine`

```mermaid
flowchart LR
    subgraph Driving ["1. Driving Adapters"]
        CLI["CLI: python -m jd_parser (extract, extract-batch, extract-and-match)"]
        API["FastAPI Controller (Mở rộng sau)"]
    end

    subgraph Core ["Application & Domain Core (jd_parser)"]
        Inbound["2. Inbound Port: IJDExtractionService"]
        subgraph Domain ["3. Domain (Pure Logic)"]
            TextProc["TextProcessor"]
            PromptBld["PromptBuilder (v1 - English Output)"]
            OutProc["OutputProcessor (Strict JSON)"]
            Validator["JDValidator (Strict Schema + Non-English Guard)"]
            Norm["JDNormalizer (Skill Taxonomy + Cross-Field Dedup)"]
            Mapper["JobDescriptionMapper (Thin Bridge)"]
        end
        subgraph Outbound ["4. Outbound Ports"]
            DocPort["IJDDocumentExtractorPort"]
            LLMPort["ILLMGeneratorPort"]
            PromptPort["IPromptRepositoryPort"]
            TaxPort["ITaxonomyRepositoryPort"]
        end
    end

    subgraph Driven ["5. Driven Adapters (Độc lập)"]
        Extractor["MarkdownHtmlExtractor (stdlib html.parser)"]
        MockLLM["MockJDLLMAdapter (CPU/Test)"]
        RealLLM["TransformersLLMAdapter / VLLMLLMAdapter (Guided JSON: JDProfile)"]
        PromptStore["FilePromptRepository (jd_extraction_v1.txt)"]
        TaxStore["JsonSkillTaxonomyRepository (data/skill_taxonomy.json)"]
    end

    subgraph Matching ["matching_engine (Hiện có)"]
        MatchSvc["IMatchingService.match(JobDescription)"]
    end

    CLI --> Inbound
    API -.-> Inbound
    Inbound --> Domain
    Inbound --> Outbound
    DocPort -.-> Extractor
    LLMPort -.-> MockLLM
    LLMPort -.-> RealLLM
    PromptPort -.-> PromptStore
    TaxPort -.-> TaxStore
    Mapper -->|"JobDescriptionPayload / JSON Contract"| MatchSvc
```

### 2.2. Luồng xử lý chi tiết

1. **Driving (`CLI` / `API`)** nhận:
   * Đường dẫn file `.md` / `.markdown` / `.html` / `.htm` (hoặc thư mục chứa nhiều file JD), hoặc
   * Chuỗi nội dung Markdown / HTML trực tiếp (kèm `jd_id` và `content_format: "auto" | "md" | "html"` tùy chọn).
2. **Inbound Service (`JDExtractionService`)** gọi **`IJDDocumentExtractorPort`** (`MarkdownHtmlExtractor`) để:
   * Kiểm tra kích thước file/text, chặn dữ liệu nhị phân (PDF/DOCX/ZIP/NUL bytes) hoặc file rỗng.
   * Tự nhận diện hoặc đọc theo định dạng `md` / `html`.
   * Với HTML: loại bỏ thẻ nhiễu (`<script>`, `<style>`, `<noscript>`, `<svg>`, `<head>`, `<nav>`, `<footer>`, comments), chuyển headings/lists/tables thành văn bản có cấu trúc để giữ ranh giới giữa các mục (*Responsibilities*, *Must-have*, *Nice-to-have*, *Benefits*).
   * Với Markdown: loại bỏ HTML script/style nhúng và chuỗi ảnh base64, giữ nguyên cấu trúc heading/bullet.
3. **Domain (`TextProcessor`)** làm sạch control characters không an toàn, giữ nguyên `\n`, `\t`.
4. **Domain (`PromptBuilder`)** lấy instruction từ **`IPromptRepositoryPort`** (`jd_extraction_v1.txt`), đóng gói JSON Schema của `JDProfile` cùng khối `JD_TEXT_BEGIN ... JD_TEXT_END`.
5. **Inbound Service** gọi **`ILLMGeneratorPort`** (`MockJDLLMAdapter`, `TransformersLLMAdapter`, hoặc `VLLMLLMAdapter` với `guided_json = JDProfile.model_json_schema()`) để sinh chuỗi JSON.
6. **Domain (`OutputProcessor` & `JDValidator`)** parse JSON nghiêm ngặt (chặn duplicate keys, NaN/Infinity, code fence lỗi) và validate schema `JDProfile`. Nếu lỗi JSON/schema và còn `retry_cap` (tối đa 1 lần), `PromptBuilder.build_correction()` tạo lượt sửa lỗi và gọi lại LLM.
7. **Domain (`JDNormalizer`)** chuẩn hóa `must_have_skills` và `nice_to_have_skills` theo `data/skill_taxonomy.json`, loại bỏ tiền tố thừa và **khử trùng chéo** (kỹ năng đã có trong `must_have_skills` sẽ được loại khỏi `nice_to_have_skills`).
8. **Domain (`JobDescriptionMapper`)** ánh xạ `JDProfile` sang **`JobDescriptionPayload`** khớp 100% với `matching_engine.domain.entities.job_description.JobDescription.from_dict()`, tự sinh `jd_id` tất định nếu người dùng không truyền.
9. **Output** trả về `JDExtractResult` (gồm `data: JDProfile`, `matching_jd: JobDescriptionPayload`, `metadata: ExtractMetadata`), xuất ra JSON/JSONL (`--format matching` hoặc `--format full`) hoặc truyền thẳng vào `IMatchingService.match()` trong lệnh `extract-and-match`.

---

## 3. Cấu trúc thư mục chi tiết trong `RESUME-MATCHING`

```text
RESUME-MATCHING/
├── configs/
│   ├── matching.toml                          # [Hiện có] Cấu hình Matching Engine
│   ├── parser.toml                            # [Hiện có] Cấu hình PDF Parser
│   ├── jd_parser.toml                         # [Mới] Cấu hình JD Parser (mode, limits, retry, taxonomy)
│   └── models.yaml                            # [Hiện có] Allowlist model Qwen2.5 (dùng chung)
├── documents/
│   ├── plan.md                                # [Hiện có] Kiến trúc Matching Engine
│   ├── pdf_parser_plan.md                     # [Hiện có] Kế hoạch pdf_parser
│   └── jd_parser_plan.md                      # [Tài liệu này] Kế hoạch jd_parser
├── src/
│   ├── matching_engine/                       # [Hiện có] Giữ nguyên
│   ├── pdf_parser/                            # [Hiện có] Giữ nguyên
│   └── jd_parser/                             # [Mới] Package JD Parser độc lập theo Hexagonal
│       ├── __init__.py
│       ├── __main__.py                        # Entrypoint: `python -m jd_parser ...`
│       ├── container.py                       # `JDParserSettings`, `JDParserContainer`
│       │
│       ├── driving/                           # [1. DRIVING ADAPTERS]
│       │   ├── __init__.py
│       │   ├── cli/
│       │   │   ├── __init__.py
│       │   │   ├── commands.py                # Commands: `extract`, `extract-batch`, `extract-and-match`
│       │   │   └── presenters.py              # Format output JSON / JSONL / Console summary
│       │   └── api/                           # (Giai đoạn sau) FastAPI endpoints
│       │       └── __init__.py
│       │
│       ├── ports/                             # [2 & 4. PORTS]
│       │   ├── __init__.py
│       │   ├── inbound/
│       │   │   ├── __init__.py
│       │   │   └── extraction_service.py      # `IJDExtractionService`, `JDExtractionService`
│       │   └── outbound/
│       │       ├── __init__.py
│       │       ├── document_extractor_port.py # `IJDDocumentExtractorPort`
│       │       ├── llm_generator_port.py      # `ILLMGeneratorPort`, `ChatMessage`, `GenerationResult`
│       │       ├── logger_port.py             # `ILoggerPort`
│       │       ├── prompt_repository_port.py  # `IPromptRepositoryPort`
│       │       └── taxonomy_repository_port.py# `ITaxonomyRepositoryPort`
│       │
│       ├── domain/                            # [3. DOMAIN - Pure Logic + Pydantic]
│       │   ├── __init__.py
│       │   ├── entities/
│       │   │   ├── __init__.py
│       │   │   ├── jd_document.py             # `JDDocumentText`, `JDDocumentFormat` ("md" | "html")
│       │   │   ├── jd_profile.py              # `JDProfile` v1.0 + `MatchingJDProfile`
│       │   │   ├── extract_result.py          # `JDExtractResult`, `ExtractMetadata`, `GenerationMetadata`
│       │   │   └── matching_bridge.py         # `JobDescriptionPayload` (contract đầu ra cho matching_engine)
│       │   ├── processing/
│       │   │   ├── __init__.py
│       │   │   ├── text_processor.py          # `TextProcessor`
│       │   │   ├── output_processor.py        # `OutputProcessor` (strict JSON parse)
│       │   │   ├── prompt_builder.py          # `PromptBuilder` (JD_TEXT_BEGIN/END & correction turn)
│       │   │   └── jd_normalizer.py           # `JDNormalizer` (skill taxonomy + cross-field dedup)
│       │   ├── validation/
│       │   │   ├── __init__.py
│       │   │   └── jd_validator.py            # `JDValidator` (strict validation + non-English warnings)
│       │   ├── mapping/
│       │   │   ├── __init__.py
│       │   │   └── jd_mapper.py               # `JobDescriptionMapper`: `JDProfile` -> `JobDescriptionPayload`
│       │   └── exceptions.py                  # Phân cấp exception `JDParserError`
│       │
│       └── driven/                            # [5. DRIVEN ADAPTERS - Độc lập]
│           ├── __init__.py
│           ├── extractors/
│           │   ├── __init__.py
│           │   └── markdown_html_extractor.py # `MarkdownHtmlExtractor` (stdlib `html.parser`)
│           ├── llm/
│           │   ├── __init__.py
│           │   ├── mock_llm_adapter.py        # `MockJDLLMAdapter`
│           │   ├── model_config.py            # Đọc & resolve `configs/models.yaml`
│           │   ├── model_manager.py           # Quản lý vòng đời model HuggingFace/NF4
│           │   ├── transformers_llm_adapter.py# `TransformersLLMAdapter`
│           │   └── vllm_llm_adapter.py        # `VLLMLLMAdapter` (guided JSON theo `JDProfile`)
│           ├── logging/
│           │   ├── __init__.py
│           │   ├── null_logger_adapter.py
│           │   └── stdlib_logger_adapter.py
│           └── storage/
│               ├── __init__.py
│               ├── file_prompt_repository.py
│               ├── json_taxonomy_repository.py
│               └── prompts/
│                   └── jd_extraction_v1.txt   # System prompt chuyên biệt bóc tách JD
└── tests/
    ├── fakes/                                 # Bổ sung FakeJDDocumentExtractor, FakeJDLLMGenerator
    ├── unit/                                  # Unit tests cho jd_parser/domain, extractor, service, llm
    └── integration/                           # Integration test: MD/HTML JD -> JobDescription -> matching_engine.match()
```

---

## 4. Hợp đồng dữ liệu & Quy tắc nghiệp vụ sát `matching_engine`

### 4.1. Output Contract (`JobDescriptionPayload`)
Khớp 1-1 với `matching_engine.domain.entities.job_description.JobDescription`:

```json
{
  "jd_id": "JD_senior_backend_a1b2c3d4",
  "role_title": "Senior Backend Engineer",
  "must_have_skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
  "nice_to_have_skills": ["Redis", "Kubernetes", "AWS"],
  "min_experience_years": 3.0,
  "education_level": "Bachelor",
  "experience_requirements": "Design and operate scalable Python microservices and data APIs with FastAPI, optimize relational queries in PostgreSQL, and containerize production workloads."
}
```

### 4.2. Quy tắc chuẩn hóa theo `HybridScorer` & `ConstraintEvaluator`
1. **Phân tách `must_have_skills` vs `nice_to_have_skills`:**
   * `HybridScorer` áp dụng cổng phạt `must_gate = 0.25 + 0.75 * must_ratio` nếu ứng viên thiếu `must_have_skills`.
   * Vì vậy `jd_extraction_v1.txt` chỉ đưa kỹ năng chuyên môn/công cụ/chứng chỉ bắt buộc vào `must_have_skills`, không đưa các cụm khẩu hiệu mềm chung chung (*"chịu áp lực"*, *"nhiệt tình"*); các mục *"Ưu tiên / Điểm cộng / Plus / Nice to have"* đưa vào `nice_to_have_skills`.
   * `JDNormalizer` ánh xạ cả hai danh sách về tên chuẩn tiếng Anh từ `data/skill_taxonomy.json` và khử trùng chéo (`must_have_skills` ưu tiên giữ lại nếu trùng với `nice_to_have_skills`).
2. **Số năm kinh nghiệm (`min_experience_years`):**
   * Số thực không âm (`>= 0.0`). Khoảng *"2–4 năm"* lấy cận dưới `2.0`; *"6 tháng"* đổi sang `0.5`; vị trí Intern / Fresher / không nêu yêu cầu gán `0.0`.
3. **Trình độ học vấn (`education_level`):**
   * Thuộc `Literal["High School", "Associate", "Bachelor", "Master", "PhD"] | None`.
   * Nếu JD thực tập sinh (*"sinh viên năm 3, năm 4"*) hoặc JD không yêu cầu bằng cấp cụ thể thì gán `null` để `ConstraintEvaluator` không áp dụng hệ số phạt bằng cấp.
4. **Yêu cầu kinh nghiệm (`experience_requirements`):**
   * 2–4 câu tiếng Anh cô đọng mô tả trách nhiệm cốt lõi và bối cảnh kỹ thuật/nghiệp vụ, phục vụ trực tiếp cho vector `experience` của `format_jd_triplet` và `format_rerank_pair`.

---

## 5. Giao diện CLI (`python -m jd_parser` / `jd-parser`)

1. **`extract`**: Bóc tách một JD từ file (`--input jd.md` hoặc `jd.html`), chuỗi trực tiếp (`--content "..." --input-format auto|md|html`), hoặc `--stdin`. Hỗ trợ `--jd-id`, `--output`, `--format matching|full`.
2. **`extract-batch`**: Bóc tách toàn bộ file `.md` / `.markdown` / `.html` / `.htm` trong một thư mục thành file `.jsonl` (hỗ trợ `-k` concurrency và `--skip-errors`).
3. **`extract-and-match`**: Bóc tách JD từ file/chuỗi `.md`/`.html` rồi đối chiếu trực tiếp với index `.faiss` của `matching_engine` (`--index-path` hoặc `--batch-id` + `--position-id`, `--top-k`, `--coarse-top-n`, `--rerank`, `--encoder`, `--output`).

---

## 6. Lộ trình triển khai & Kiểm thử

1. **Pha 1 – Domain & Schema (`src/jd_parser/domain/`):** Entities, Exceptions, `TextProcessor`, `OutputProcessor`, `PromptBuilder`, `JDValidator`, `JDNormalizer`, `JobDescriptionMapper`.
2. **Pha 2 – Ports & Driven Adapters (`ports/`, `driven/`):** `MarkdownHtmlExtractor`, `FilePromptRepository` + `jd_extraction_v1.txt`, `JsonSkillTaxonomyRepository`, bộ LLM adapters độc lập (`mock`, `transformers`, `vllm`), `logging`.
3. **Pha 3 – Service, Container & Config (`extraction_service.py`, `container.py`, `configs/jd_parser.toml`).**
4. **Pha 4 – Driving CLI & Packaging (`driving/cli/`, `pyproject.toml` với script `jd-parser`).**
5. **Pha 5 – Kiểm thử (`tests/unit/` & `tests/integration/`):**
   * Unit test `MarkdownHtmlExtractor` (HTML có `<script>/<style>/<table>/<ul>`, Markdown thực tế, chuỗi trực tiếp `auto|md|html`, từ chối file nhị phân/rỗng/vượt giới hạn).
   * Unit test `JDValidator`, `JDNormalizer`, `JobDescriptionMapper`, `JDExtractionService` (luồng đơn, retry, batch).
   * Integration test khép kín: `JD (.md / .html)` $\rightarrow$ `jd_parser` $\rightarrow$ `JobDescription.from_dict()` $\rightarrow$ `matching_engine.match()`.
