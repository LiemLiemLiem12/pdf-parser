# Tài Liệu Thiết Kế Kiến Trúc: CV-JD Matching & Ranking Engine

## 1. Tổng quan hệ thống (Overview)

**CV-JD Matching & Ranking Engine** là một **Core Engine / Python Library** độc lập, tiếp nhận dữ liệu đã được bóc tách và chuẩn hóa dưới dạng cấu trúc (Python dict/Pydantic model hoặc JSON) từ module *CV Parsing & JD Extraction*. Hệ thống thực hiện việc đối chiếu ngữ nghĩa (Semantic Matching), kiểm tra điều kiện cứng (Hard Constraints), tính điểm tương đồng đa trường (Multi-Field Hybrid Scoring) và xếp hạng ứng viên phù hợp nhất cho từng vị trí tuyển dụng.

### Phạm vi giai đoạn hiện tại (Core-First & CLI Scope)
* **Kiến trúc Hexagonal (Ports & Adapters):** Hệ thống được tổ chức tách bạch theo luồng `Driving -> Inbound Port -> Domain -> Outbound Port -> Driven`. Tầng **Domain** được giữ thuần khiết (Pure Python — chỉ chứa thực thể, chuẩn hóa kỹ năng và thuật toán tính điểm/xếp hạng), không phụ thuộc vào thư viện hạ tầng nặng hay cơ sở dữ liệu.
* **Driving hiện tại ưu tiên CLI (`python -m ...`):** Tạm thời chưa triển khai tầng HTTP API; toàn bộ tính năng lập chỉ mục, xếp hạng và đánh giá mô hình được vận hành qua giao diện dòng lệnh (CLI) để tập trung tối ưu độ chính xác thuật toán và tốc độ xử lý.
* **Trừu tượng hóa ML Runtime & Database qua Outbound Ports:** Tầng **Service** đóng vai trò **Inbound Port** để dễ dàng gắn thêm **FastAPI Controller** về sau; tầng **Outbound Port** định nghĩa các giao diện chuẩn cho cả **Repository** (`ICandidateRepository`) lẫn **ML Inference** (`Encoder`, `Reranker`). **Ở giai đoạn đầu**, hệ thống sử dụng trực tiếp `FaissCandidateRepository` lưu thẳng vector xuống một file `.faiss` trên ổ cứng (`data/storage/candidates.faiss`) mà không cần dựng Database Server; giai đoạn sau có thể mở rộng sang `Qdrant Server / PostgreSQL + pgvector`.

### Mục tiêu thiết kế
* **Độ chính xác cao:** Kết hợp giữa đối chiếu từ khóa kỹ năng chuẩn hóa và hiểu ngữ nghĩa sâu thông qua mô hình Transformer đa ngôn ngữ (`BAAI/bge-m3`).
* **Tính giải thích được (Explainable AI):** Cung cấp điểm số chi tiết cho từng hạng mục (*Kỹ năng*, *Kinh nghiệm*, *Vị trí*) và lý do/điểm trừ điều kiện cứng giúp nhà tuyển dụng hiểu rõ kết quả xếp hạng.
* **Hiệu năng & Lưu trữ gọn nhẹ từ Giai đoạn 1:** Tách biệt luồng lập chỉ mục (Offline Indexing) và luồng truy vấn xếp hạng (Ranking); lưu trữ trực tiếp Multi-Vector xuống file `.faiss` trên đĩa cứng ở giai đoạn phát triển Core/CLI và sẵn sàng nâng cấp lên `Qdrant Server / pgvector` khi lên production.

---

## 2. Kiến trúc hệ thống (System Architecture)

### 2.1. Kiến trúc phần mềm Hexagonal (Ports & Adapters)

Hệ thống được thiết kế theo kiến trúc **Hexagonal (Ports & Adapters)** với luồng tương tác xuyên suốt:
**`Driving Adapter` $\rightarrow$ `Inbound Port (Service)` $\rightarrow$ `Domain (Pure Scoring & Rules)` $\rightarrow$ `Outbound Port (Repository & ML Ports)` $\rightarrow$ `Driven Adapter (DB & ML Runtime)`**

```mermaid
flowchart LR
    subgraph Driving ["1. Driving Adapters (Giao tiếp đầu vào)"]
        CLI["CLI Runner (Hiện tại): python -m matching_engine"]
        FastAPI["FastAPI Controller (Tương lai): REST Endpoints"]
    end

    subgraph HexCore ["Application & Domain Core (Pure Python)"]
        direction LR
        subgraph Inbound ["2. Inbound Ports"]
            Service["Application Services (Indexing, Matching, Evaluation)"]
        end

        subgraph Domain ["3. Domain (Pure Algorithmic Core)"]
            direction TB
            Entities["Domain Entities (CVProfile, JobDescription, MatchResult)"]
            Normalizer["Skill & Entity Normalizer"]
            Scorer["Hybrid Scorer, Hard Constraints & Ranking Metrics"]
        end

        subgraph Outbound ["4. Outbound Ports"]
            RepoPort["Repository Ports (ICandidateRepo, ITaxonomyRepo)"]
            MLPort["ML Inference Ports (ITextEncoderPort, IRerankerPort)"]
        end
    end

    subgraph Driven ["5. Driven Adapters (Hạ tầng DB & ML Runtime)"]
        VectorDB[("Vector Storage: File .faiss trên ổ cứng (Giai đoạn 1) / Qdrant, pgvector (Mở rộng)")]
        FileStore[("File Adapter (skill_taxonomy.json, Dataset)")]
        MLRuntime["ML Adapters (PyTorch / ONNX: BGE-M3 & Reranker)"]
    end

    CLI -->|"Gọi Use Case"| Service
    FastAPI -.->|"Tích hợp sau"| Service
    Service -->|"Gọi logic thuật toán"| Domain
    Service -->|"Truy xuất / Lưu trữ"| RepoPort
    Service -->|"Yêu cầu sinh Vector / Rerank"| MLPort
    RepoPort -.->|"Triển khai bởi"| VectorDB
    RepoPort -.->|"Triển khai bởi"| FileStore
    MLPort -.->|"Triển khai bởi"| MLRuntime
```

#### Vai trò các tầng trong kiến trúc Hexagonal:
1. **Driving Adapters (Primary Adapters):** Là điểm tiếp nhận yêu cầu từ tác nhân bên ngoài và kích hoạt hệ thống thông qua *Inbound Port*.
   * **Hiện tại:** Hỗ trợ **CLI** chạy trực tiếp qua `python -m matching_engine <command>` (nhận file JSON/JSONL từ module *CV Parsing & JD Extraction*, chạy lập chỉ mục hoặc benchmark).
   * **Tương lai:** Bổ sung tầng **Controller của FastAPI** nhận HTTP Request, validate DTO rồi gọi trực tiếp vào cùng Inbound Port mà không thay đổi code xử lý bên dưới.
2. **Inbound Ports (Services / Use Cases):** Đóng vai trò cổng vào của tầng lõi (`IIndexingService`, `IMatchingService`, `IEvaluationService`) và lớp nhạc trưởng điều phối (*Orchestrator*): nhận dữ liệu đầu vào $\rightarrow$ gọi *Domain* chuẩn hóa $\rightarrow$ gọi *ML Outbound Port* sinh vector $\rightarrow$ gọi *Repository Outbound Port* lưu/truy vấn ứng viên $\rightarrow$ gọi *Domain* chấm điểm & xếp hạng.
3. **Domain (Pure Business & Algorithmic Core):** Giữ hoàn toàn thuần khiết (**Pure Python**, không phụ thuộc `torch`, `sentence-transformers` hay thư viện DB). Chứa các thực thể cốt lõi (`CVProfile`, `JobDescription`, `MatchResult`), thuật toán chuẩn hóa kỹ năng (*Normalizer*), công thức tính điểm lai đa trường (*HybridScorer*), kiểm tra và phạt điều kiện cứng (*ConstraintEvaluator*) cùng các công thức đánh giá (`NDCG@K`, `MRR`, `Recall@K`).
4. **Outbound Ports (Repositories & ML Contracts):** Định nghĩa các interface trừu tượng (Python `Protocol` / `ABC`) cho mọi tác vụ phụ thuộc hạ tầng bên ngoài:
   * **Repository Ports:** `ICandidateRepository` (lưu trữ và tìm kiếm tương đồng vector ứng viên trên DB), `ITaxonomyRepository` (nạp từ điển kỹ năng).
   * **ML Inference Ports:** `ITextEncoderPort` (mã hóa văn bản thành multi-vector) và `IRerankerPort` (chấm điểm Cross-Encoder).
5. **Driven Adapters (Secondary Adapters):** Hiện thực hóa các *Outbound Port* để làm việc với thư viện nặng và lưu trữ vật lý:
   * **Persistence Adapters:** **Giai đoạn 1** triển khai `FaissCandidateRepository` ghi trực tiếp Multi-Vector ra file nhị phân `.faiss` trên ổ cứng (`data/storage/candidates.faiss` đi kèm `candidates.meta.json`); giai đoạn sau mở rộng thêm `Qdrant Local / Server` hoặc `PostgreSQL + pgvector` mà không sửa logic tầng trên.
   * **ML Runtime Adapters:** Nạp và thực thi mô hình `BAAI/bge-m3` cùng `BAAI/bge-reranker-v2-m3` trên CPU/GPU (PyTorch / SentenceTransformers / ONNX). Thiết kế này cho phép dùng `FakeEncoder` và `FakeCandidateRepository` siêu nhẹ khi chạy Unit Test mà không cần GPU.

---

### 2.2. Luồng thuật toán Two-Stage Retrieval & Multi-Vector xuyên qua Domain và Ports

Đi sâu vào quy trình xử lý nghiệp vụ và học máy, hệ thống kết hợp các phép biến đổi thuần túy trong **Domain** với khả năng tính toán/truy xuất qua **Outbound Ports**:

```mermaid
flowchart TD
    Input["Dữ liệu CV / JD từ Inbound Service"] --> Normalizer["1. Skill & Entity Normalizer (Domain - Pure Python)"]
    
    Normalizer --> Encoder
    subgraph Encoder ["2. Feature Encoding (Outbound ITextEncoderPort -> Driven BGE-M3)"]
        VecSkills["Vector_Skills (1024-d)"]
        VecExp["Vector_Experience (1024-d)"]
        VecRole["Vector_Role (1024-d)"]
    end

    VecSkills & VecExp & VecRole --> RepoPort["3. Candidate Repository (Outbound ICandidateRepository -> Driven DB)"]

    RepoPort <--> Stage1
    subgraph Ranker ["4. Two-Stage Retrieval & Hybrid Ranking"]
        Stage1["Giai đoạn 1: Coarse Retrieval (Truy vấn ANN/Cosine Top-N qua Repository Port)"]
        Stage2["Giai đoạn 2: Hybrid Scoring & Hard Filter (Domain: Điểm trọng số + Phạt điều kiện cứng)"]
        Stage3["Giai đoạn 3 (Tùy chọn): Cross-Encoder Rerank (Outbound IRerankerPort -> Driven BGE-Reranker)"]
    end

    Stage1 --> Stage2
    Stage2 --> Stage3
    Stage3 --> Output["Output: list[MatchResult] (Ranked Candidates + Explainable Scores)"]
```

#### Phân bổ trách nhiệm các module xử lý:
1. **Skill & Entity Normalizer (`Domain`):** Ánh xạ các biến thể kỹ năng về chuẩn chung dựa trên bộ từ điển phân loại (*Skill Taxonomy*) trước khi sinh vector (ví dụ: `K8s` $\rightarrow$ `Kubernetes`, `Postgres` $\rightarrow$ `PostgreSQL`).
2. **Feature Encoder (`Outbound Port` $\rightarrow$ `Driven ML`):** Triển khai `ITextEncoderPort` bằng mô hình `BAAI/bge-m3` để chuyển đổi từng trường thông tin của CV và JD thành 3 vector độc lập (`skills`, `experience`, `role`), hỗ trợ cả encode đơn lẻ và theo batch.
3. **Candidate Vector Repository (`Outbound Port` $\rightarrow$ `Driven DB`):** Triển khai `ICandidateRepository` để lưu trữ đồng thời bộ multi-vector và metadata cấu trúc (số năm kinh nghiệm, bằng cấp) phục vụ lọc sơ bộ (*Coarse Retrieval*).
4. **Hybrid Scorer & Constraint Evaluator (`Domain`):** Tính toán điểm tương đồng đa trường, áp dụng hệ số phạt điều kiện cứng và tổng hợp lý do giải thích kết quả (*Explainable AI*).
5. **Cross-Encoder Reranker (`Outbound Port` $\rightarrow$ `Driven ML`):** Triển khai `IRerankerPort` bằng `BAAI/bge-reranker-v2-m3` để tinh chỉnh thứ tự Top-K ứng viên tiềm năng nhất khi bật chế độ độ chính xác cao.
6. **Evaluation Module (`Domain` + `Inbound Service`):** Các công thức toán học `NDCG@K`, `MRR`, `Recall@K` nằm trong `Domain`, được `EvaluationService` điều phối trên *Golden Evaluation Dataset*.

---

## 3. Luồng xử lý dữ liệu & Cấu trúc thư mục (Data Flow & Project Structure)

Hệ thống vận hành theo 2 luồng nghiệp vụ tách biệt đi qua đầy đủ 5 lớp của kiến trúc Hexagonal:

```mermaid
sequenceDiagram
    autonumber
    participant Driving as Driving (CLI / FastAPI)
    participant Service as Inbound Port (Service)
    participant Domain as Domain (Normalizer & Scorer)
    participant Ports as Outbound Ports (ML & Repo)
    participant Driven as Driven (BGE-M3 & Vector DB)

    Note over Driving, Driven: LUỒNG 1: LẬP CHỈ MỤC CV (OFFLINE / BATCH INDEXING)
    Driving->>Service: index_cv(cv_dto) / index_batch(cv_list)
    Service->>Domain: Chuẩn hóa skills & role_title (SkillNormalizer)
    Domain-->>Service: Trả về CVProfile đã chuẩn hóa
    Service->>Ports: encoder_port.encode_cv(cv_profile)
    Ports->>Driven: Chạy BGE-M3 sinh 3 Vectors (1024-d)
    Driven-->>Service: Trả về Multi-Vector (skills, exp, role)
    Service->>Ports: candidate_repo.save(cv_profile, vectors)
    Ports->>Driven: Ghi dữ liệu vật lý vào Vector / Relational DB
    Driven-->>Service: Xác nhận lưu thành công
    Service-->>Driving: Trả về IndexResult (cv_id, status)

    Note over Driving, Driven: LUỒNG 2: CHẤM ĐIỂM & XẾP HẠNG (RANKING)
    Driving->>Service: match(jd_dto, top_k=10)
    Service->>Domain: Chuẩn hóa dữ liệu JD (SkillNormalizer)
    Domain-->>Service: Trả về JobDescription đã chuẩn hóa
    Service->>Ports: encoder_port.encode_jd(jd_entity)
    Ports->>Driven: Chạy BGE-M3 sinh JD Vectors
    Driven-->>Service: Trả về JD Multi-Vector
    Service->>Ports: candidate_repo.search_similar(jd_vectors, top_n=50)
    Ports->>Driven: Truy vấn ANN / Cosine Search trên DB
    Driven-->>Service: Danh sách Top-N Candidate + Vectors + Metadata
    Service->>Domain: Tính Hybrid Score & kiểm tra Hard Constraints
    Domain-->>Service: Danh sách điểm sơ bộ & giải thích chi tiết
    opt Bật chế độ Cross-Encoder Rerank
        Service->>Ports: reranker_port.rerank(jd_entity, top_candidates)
        Ports->>Driven: Chạy BGE-Reranker chấm điểm chéo
        Driven-->>Service: Điểm rerank tinh chỉnh
    end
    Service-->>Driving: Trả về list[MatchResult] Top-K kèm giải thích điểm
```

### Phương pháp tính điểm Baseline (Hybrid Multi-Field Scoring)

Điểm tương đồng tổng thể của một cặp `(CV, JD)` được tính trong tầng **Domain** theo công thức:

$$\text{Total Score} = \left( w_1 \cdot S_{\text{skills}} + w_2 \cdot S_{\text{experience}} + w_3 \cdot S_{\text{role}} \right) \times P_{\text{constraints}}$$

Trong đó:
* **$S_{\text{skills}}$ (Trọng số mặc định $w_1 = 0.45$):** Kết hợp giữa tỷ lệ trùng khớp chính xác các kỹ năng bắt buộc (*Exact Match*) và độ tương đồng Cosine giữa vector kỹ năng của CV và JD (*Semantic Match*).
* **$S_{\text{experience}}$ (Trọng số mặc định $w_2 = 0.35$):** Độ tương đồng Cosine giữa vector tóm tắt kinh nghiệm làm việc (`experience_summary`) của CV và mô tả yêu cầu công việc của JD.
* **$S_{\text{role}}$ (Trọng số mặc định $w_3 = 0.20$):** Độ tương đồng Cosine giữa chức danh (`role_title`) của CV và JD.
* **$P_{\text{constraints}} \in (0, 1]$:** Hệ số điều chỉnh dựa trên các điều kiện cứng (ví dụ: nếu ứng viên thiếu số năm kinh nghiệm tối thiểu so với yêu cầu JD, hệ số này sẽ giảm tuyến tính để hạ bậc xếp hạng).

### Cấu trúc thư mục dự án theo Hexagonal Architecture

```text
RESUME-MATCHING/
├── configs/
│   └── matching.toml                         # [Đã tạo] Cấu hình trọng số (w1, w2, w3), model, đường dẫn
├── data/                                     # [Đã tạo] skill_taxonomy.json, sample CVs/JDs, golden dataset
│   └── storage/                              # [Giai đoạn 1] Lưu file vector trực tiếp trên ổ cứng
│       ├── candidates.faiss                  # File nhị phân FAISS IndexIDMap2(IndexFlatIP) chứa Multi-Vector
│       └── candidates.meta.json              # Metadata CVProfile & bảng ánh xạ cv_id <-> int_id đi kèm
├── src/
│   └── matching_engine/
│       ├── __init__.py
│       ├── __main__.py                       # [Đã tạo] Entrypoint chạy CLI: `python -m matching_engine ...`
│       ├── container.py                      # [Đã tạo] DI / Wiring (`AppContainer`, `faiss_candidate_repository`)
│       │
│       ├── driving/                          # [1. DRIVING] Adapters tiếp nhận request từ bên ngoài
│       │   ├── cli/                          # [Đã tạo] Giao diện dòng lệnh
│       │   │   ├── commands.py               # Định nghĩa lệnh: index, match, evaluate
│       │   │   └── presenters.py             # Format kết quả ra bảng console & xuất file JSON
│       │   └── api/                          # (Giai đoạn sau) Giao diện REST API với FastAPI
│       │
│       ├── ports/                            # Các cổng giao tiếp (Contracts / ABCs)
│       │   ├── inbound/                      # [2. INBOUND PORT] Application Services / Use Cases
│       │   │   ├── indexing_service.py       # [Đã tạo] IIndexingService & IndexingService
│       │   │   ├── matching_service.py       # [Đã tạo] IMatchingService & MatchingService
│       │   │   └── evaluation_service.py     # [Đã tạo] IEvaluationService & EvaluationService
│       │   └── outbound/                     # [4. OUTBOUND PORT] Interfaces cho Lưu trữ & ML Runtime
│       │       ├── candidate_repository.py   # [Đã tạo] ICandidateRepository
│       │       ├── taxonomy_repository.py    # [Đã tạo] ITaxonomyRepository
│       │       ├── encoder_port.py           # [Đã tạo] ITextEncoderPort
│       │       └── reranker_port.py          # [Đã tạo] IRerankerPort
│       │
│       ├── domain/                           # [3. DOMAIN] Lõi nghiệp vụ & Thuật toán thuần (Pure Python)
│       │   ├── entities/                     # [Đã tạo] candidate.py, job_description.py, match_result.py, evaluation.py
│       │   ├── normalization/
│       │   │   └── skill_normalizer.py       # [Đã tạo] Chuẩn hóa kỹ năng & vị trí từ Taxonomy
│       │   ├── scoring/                      # [Đã tạo] Thuật toán chấm điểm, lọc cứng & độ đo xếp hạng
│       │   │   ├── hybrid_scorer.py          # Công thức tính điểm đa trường (w1, w2, w3) & Cosine
│       │   │   ├── constraint_evaluator.py   # Kiểm tra và tính hệ số phạt điều kiện cứng
│       │   │   └── metrics.py                # Độ đo đánh giá xếp hạng: NDCG@K, MRR, Recall@K
│       │   └── exceptions.py                 # [Đã tạo] Các ngoại lệ nghiệp vụ của Domain
│       │
│       └── driven/                           # [5. DRIVEN] Adapters kết nối hạ tầng Lưu trữ & ML Runtime
│           ├── ml/                           # [Đã tạo] Hạ tầng chạy mô hình học máy
│           │   ├── bge_encoder_adapter.py    # Triển khai ITextEncoderPort với BAAI/bge-m3
│           │   ├── bge_reranker_adapter.py   # Triển khai IRerankerPort với BAAI/bge-reranker-v2-m3
│           │   └── hashing_encoder_adapter.py# Bộ mã hóa băm n-gram nhẹ phục vụ test/chạy nhanh offline
│           ├── repositories/
│           │   └── faiss_repository.py       # [Đã tạo - Giai đoạn 1] Lưu trực tiếp ra file `.faiss` trên ổ cứng
│           └── storage/
│               └── json_taxonomy_loader.py   # [Đã tạo] Đọc skill_taxonomy.json từ hệ thống file
│
└── tests/                                    # [Đã tạo] Kiểm thử độc lập theo từng tầng Hexagonal
    ├── fakes/                                # FakeCandidateRepository, FakeEncoder, FakeReranker
    ├── unit/                                 # test_domain_core.py, test_faiss_repository.py
    └── integration/                          # test_services_and_cli.py (End-to-end CLI index/match/evaluate)
```

### Cơ chế lưu trữ Multi-Vector trực tiếp vào 1 file `.faiss` (Giai đoạn 1)

Thay vì phải tách rời 3 file index riêng biệt cho 3 trường (`skills`, `experience`, `role`), `FaissCandidateRepository` nén cả 3 vào **một file nhị phân `candidates.faiss` duy nhất** bằng `faiss.IndexIDMap2(faiss.IndexFlatIP(3 * D))` (với $D = 1024 \Rightarrow 3072$ chiều):

1. **Khi lưu CV (`save` / `save_batch`):** Từng vector thành phần được chuẩn hóa L2 độc lập thành vector đơn vị ($\|\hat{v}\|_2 = 1$) rồi ghép nối tiếp:
   $$\mathbf{V}_{\text{cv}} = \left[\hat{v}_{\text{skills}} \;\|\; \hat{v}_{\text{experience}} \;\|\; \hat{v}_{\text{role}}\right] \in \mathbb{R}^{3072}$$
   Dữ liệu nhị phân được ghi theo cơ chế **atomic write** (`.tmp` $\rightarrow$ `os.replace`) xuống `data/storage/candidates.faiss`, đồng thời metadata `CVProfile` và bảng ánh xạ `cv_id <-> int_id` được đồng bộ sang `candidates.meta.json`. Hỗ trợ tự động cập nhật đè (*Upsert*) theo `cv_id` mà không sinh vector rác trùng lặp, và khôi phục ngược lại đủ 3 vector gốc qua `index.reconstruct(int_id)` cho bước chấm điểm chi tiết ở tầng `Domain`.
2. **Khi truy vấn JD (`search_similar`):** Các trọng số $(w_1, w_2, w_3)$ được nhân trực tiếp vào vector truy vấn của JD tại thời điểm tìm kiếm:
   $$\mathbf{Q}_{\text{jd}} = \left[w_1 \hat{u}_{\text{skills}} \;\|\; w_2 \hat{u}_{\text{experience}} \;\|\; w_3 \hat{u}_{\text{role}}\right] \in \mathbb{R}^{3072}$$
   Nhờ tính chất tích vô hướng $\langle \mathbf{Q}_{\text{jd}}, \mathbf{V}_{\text{cv}} \rangle = w_1 \cos(\text{skills}) + w_2 \cos(\text{exp}) + w_3 \cos(\text{role})$, bạn có thể **thay đổi hoặc grid-search bộ trọng số $(w_1, w_2, w_3)$ tùy ý khi thực nghiệm mà không bao giờ phải encode hay index lại file `.faiss`**.
3. **Instance tạo sẵn (`faiss_candidate_repository`):** Đã được khởi tạo sẵn theo cơ chế *lazy-loading* tại `matching_engine.container.faiss_candidate_repository` (và `get_candidate_repository()`), sẵn sàng để tiêm trực tiếp vào `IndexingService` và `MatchingService`.

### Minh họa vận hành tầng Driving (CLI hiện tại & FastAPI tương lai)

* **Giai đoạn hiện tại — Chạy qua CLI (`driving/cli`):**
  ```bash
  # Lập chỉ mục một CV hoặc cả thư mục CV vào DB
  python -m matching_engine index --input data/cv_sample.json

  # Đối chiếu và lấy Top 10 ứng viên phù hợp nhất cho một JD
  python -m matching_engine match --jd data/jd_sample.json --top-k 10 --output results.json

  # Chạy đánh giá độ chính xác mô hình trên tập Golden Dataset
  python -m matching_engine evaluate --dataset data/golden_eval_dataset.jsonl --k 10
  ```
* **Giai đoạn mở rộng — Gắn FastAPI Controller (`driving/api`):**
  Khi chuyển sang môi trường microservice, chỉ cần viết thêm `matching_controller.py` nhận request `POST /api/v1/match`, inject trực tiếp instance của `MatchingService` (*Inbound Port*) từ `container.py` mà hoàn toàn không cần chỉnh sửa `domain/`, `ports/` hay `driven/`.

---

## 4. Tài nguyên & Dataset cần sử dụng

Để triển khai từ giai đoạn Baseline đến tối ưu hóa mô hình, cần chuẩn bị 3 nhóm dữ liệu chính:

| STT | Tên Dataset / Tài nguyên | Mục đích sử dụng | Nguồn tham khảo / Cách thu thập |
| :--- | :--- | :--- | :--- |
| **1** | **Skill Taxonomy & Synonyms Dictionary** | Chuẩn hóa tên kỹ năng, gộp các từ viết tắt và từ đồng nghĩa trước khi tính điểm. | StackOverflow Tags Dataset, ESCO (European Skills, Competences, Qualifications and Occupations) hoặc tự tổng hợp từ dữ liệu nội bộ. |
| **2** | **Public Resume-JD Pairs** | Thử nghiệm pipeline, kiểm tra tốc độ và benchmark mô hình ở bước khởi đầu. | HuggingFace (`cnamuangtoun/resume-job-description-fit`), Kaggle Resume & Job Description Datasets. |
| **3** | **Golden Evaluation Dataset** | Đánh giá độ chính xác xếp hạng (`NDCG@K`, `MRR`) và tinh chỉnh trọng số ($w_1, w_2, w_3$). | Trích xuất ~20-30 JD thực tế và ~50-100 CV nội bộ qua service Parse, sau đó gán nhãn chéo (khoảng 500 cặp). |

---

## 5. Mẫu Dataset cần chuẩn bị (Data Schemas)

### 5.1. Mẫu dữ liệu đầu vào (Input JSON Contract)
Dữ liệu đầu ra từ service Parse và đưa vào Matching Engine cần tuân thủ cấu trúc chuẩn hóa dưới đây:

**Mẫu JSON của JD (`jd_sample.json`):**
```json
{
  "jd_id": "JD_2026_001",
  "role_title": "Senior Backend Engineer (Node.js)",
  "must_have_skills": ["Node.js", "TypeScript", "PostgreSQL", "Docker"],
  "nice_to_have_skills": ["AWS", "Redis", "Kubernetes"],
  "min_experience_years": 3.0,
  "education_level": "Bachelor",
  "experience_requirements": "Thiết kế và phát triển hệ thống microservices hiệu năng cao, tối ưu hóa truy vấn cơ sở dữ liệu quan hệ và xây dựng CI/CD pipeline."
}
```

**Mẫu JSON của CV (`cv_sample.json`):**
```json
{
  "cv_id": "CV_98412",
  "role_title": "Backend Developer",
  "skills": ["JavaScript", "TypeScript", "Node.js", "NestJS", "MySQL", "PostgreSQL", "Docker", "AWS EC2"],
  "experience_years": 3.5,
  "education_level": "Bachelor",
  "experience_summary": "3.5 năm kinh nghiệm phát triển RESTful API và microservices bằng NestJS/Node.js. Từng tối ưu hóa hiệu năng PostgreSQL giảm 40% độ trễ truy vấn và triển khai hệ thống trên AWS EC2 với Docker."
}
```

### 5.2. Mẫu từ điển chuẩn hóa kỹ năng (`skill_taxonomy.json`)
Dùng cho module *Normalizer* để đồng nhất dữ liệu:

```json
{
  "PostgreSQL": ["postgres", "postgresql", "psql", "pg"],
  "Kubernetes": ["k8s", "kubernetes", "kube"],
  "TypeScript": ["ts", "typescript"],
  "Node.js": ["nodejs", "node.js", "node js", "node"],
  "Amazon Web Services": ["aws", "amazon web services", "aws cloud"]
}
```

### 5.3. Mẫu tập dữ liệu đánh giá chuẩn (`golden_eval_dataset.jsonl`)
Mỗi dòng là một cặp `(JD, CV)` đã được gán nhãn điểm chuẩn (Ground Truth) bởi chuyên gia tuyển dụng hoặc quy trình *LLM-as-a-Judge* để đo lường chất lượng xếp hạng:

```json
{
  "pair_id": "PAIR_001",
  "jd_id": "JD_2026_001",
  "cv_id": "CV_98412",
  "ground_truth": {
    "overall_score": 0.92,
    "relevance_grade": 3,
    "sub_scores": {
      "skills_match": 0.95,
      "experience_match": 0.90,
      "role_match": 0.88
    },
    "notes": "Đáp ứng toàn bộ kỹ năng bắt buộc, đúng số năm kinh nghiệm và có kinh nghiệm tối ưu PostgreSQL thực tế."
  }
}
```

*Ghi chú về thang điểm `relevance_grade` để tính `NDCG@K`:*
* `3`: **Strong Match** (Phù hợp xuất sắc, ưu tiên phỏng vấn ngay).
* `2`: **Good Match** (Đáp ứng các tiêu chí chính, có thể cân nhắc).
* `1`: **Partial Match** (Cùng ngành nhưng thiếu kỹ năng lõi hoặc thiếu năm kinh nghiệm).
* `0`: **Mismatch** (Không phù hợp).

### 5.4. Mẫu dữ liệu đầu ra của Inbound Service (`MatchResult`)
Kết quả trả về từ phương thức `matching_service.match(jd_input, top_k)` (Inbound Port) cho tầng Driving (CLI hoặc FastAPI Controller) dưới dạng danh sách đối tượng có cấu trúc (Pydantic model / JSON):

```json
{
  "jd_id": "JD_2026_001",
  "cv_id": "CV_98412",
  "rank": 1,
  "total_score": 0.89,
  "score_breakdown": {
    "skills_score": 0.92,
    "experience_score": 0.88,
    "role_score": 0.84,
    "constraint_penalty": 1.0
  },
  "explanation": {
    "matched_must_have_skills": ["Node.js", "TypeScript", "PostgreSQL", "Docker"],
    "missing_must_have_skills": [],
    "matched_nice_to_have_skills": ["Amazon Web Services"],
    "constraint_notes": ["Đạt yêu cầu kinh nghiệm (3.5 >= 3.0 năm)"]
  }
}
```