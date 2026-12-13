# CV-JD Matching & Ranking Engine

Module đối chiếu ngữ nghĩa và xếp hạng ứng viên theo kiến trúc **Hexagonal (Ports & Adapters)**:
`Driving (CLI / FastAPI) -> Inbound Port (Services) -> Domain (Pure Python) -> Outbound Port (Repo & ML) -> Driven (.faiss & BGE-M3)`

## 1. Cài đặt môi trường

```powershell
cd RESUME-MATCHING
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Gói cơ bản (FAISS + NumPy lưu trữ file .faiss trên ổ cứng)
pip install -r requirements.txt -e .

# Cài thêm gói ML khi chạy thực tế với BAAI/bge-m3 & BAAI/bge-reranker-v2-m3
pip install -r requirements-ml.txt

# Gói phát triển & kiểm thử
pip install -r requirements-dev.txt
```

## 2. Chạy qua CLI (`python -m matching_engine`)

### 2.1. Lập chỉ mục CV vào file `data/storage/candidates.faiss`
```powershell
# Chạy với mô hình Transformer chuẩn (BAAI/bge-m3):
python -m matching_engine index --input data/sample_cvs.jsonl

# Hoặc chạy thử nghiệm siêu nhẹ offline (không cần tải model 2GB):
python -m matching_engine index --input data/sample_cvs.jsonl --encoder hashing
```

### 2.2. Đối chiếu và xếp hạng Top-K ứng viên cho JD
```powershell
python -m matching_engine match --jd data/jd_sample.json --top-k 5 --output results.json

# Bật thêm Giai đoạn 3 Cross-Encoder Rerank:
python -m matching_engine match --jd data/jd_sample.json --top-k 5 --rerank --output results.json
```

### 2.3. Đánh giá chất lượng mô hình (`NDCG@K`, `MRR`, `Recall@K`)
```powershell
python -m matching_engine evaluate --dataset data/golden_eval_dataset.jsonl --k 5 --output eval_report.json
```

## 3. Chạy kiểm thử (Unit & Integration Tests)

```powershell
# Chạy không cần cài thêm thư viện ngoài (dùng unittest chuẩn của Python):
py -3.12 -m unittest discover -s tests -t . -p "test_*.py" -v

# Hoặc dùng pytest sau khi cài requirements-dev.txt:
pytest
```

## 4. Chạy Unified HTTP API Server (1 Port duy nhất)

```powershell
# Cài thêm dependencies cho FastAPI server
pip install -r requirements-api.txt

# Khởi chạy toàn bộ API (JD Parser, CV Parser + Upsert, Matching, Scopes) trên 1 port chung:
python -m ats_api --host 0.0.0.0 --port 8000
```

Tài liệu Swagger UI tự động tại: `http://localhost:8000/docs`
