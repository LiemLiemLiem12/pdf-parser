# Nhật Ký Thực Nghiệm & Đánh Giá Mô Hình (Experiment Diary)

Tài liệu này lưu trữ lịch sử chạy thực nghiệm, cấu hình thành phần, dữ liệu đầu vào/đầu ra, kết quả đo lường và các phân tích chuyên sâu qua từng giai đoạn phát triển của **CV-JD Matching & Ranking Engine** (phục vụ đối chiếu tiến độ và viết báo cáo KLTN).

---

## Entry #01 — Đánh giá Baseline lần đầu trên tập Test (`k = 100`)

### 1. Thông tin giai đoạn & Môi trường chạy
* **Ngày ghi nhận:** `05/12/2026` (`2026-12-05`)
* **Giai đoạn dự án:** **Giai đoạn 1 — Core-First & CLI Baseline** (Git commit: `07a3653` - *"add: baseline"*)
* **Môi trường thực thi:** Google Colab (Linux, Python 3.13, PyTorch + CUDA, `faiss-cpu 1.16.0`, `sentence-transformers 5.7.0`)
* **Mục tiêu lần chạy:** Kiểm thử luồng đánh giá đầu-cuối (`End-to-End Offline Evaluation`) của kiến trúc Hexagonal với bộ dữ liệu `test` và ghi nhận đường cơ sở (baseline metrics) cho 3 chỉ số `NDCG@100`, `MRR`, `Recall@100`.

---

### 2. Các thành phần hệ thống sử dụng (System Components & Config)

Thực nghiệm vận hành trên pipeline **Two-Stage Retrieval & Multi-Field Hybrid Ranking** cấu hình tại `configs/matching.toml`:

| Tầng / Module | Thành phần cụ thể | Cấu hình / Tham số áp dụng |
| :--- | :--- | :--- |
| **Driving Adapter** | CLI (`matching_engine.driving.cli.commands`) | Subcommand `evaluate` |
| **Inbound Services** | `IndexingService`, `MatchingService`, `EvaluationService` | `min_relevant_grade = 2` (cho `MRR` và `Recall@K`) |
| **Skill Normalizer** | `SkillNormalizer` + `data/skill_taxonomy.json` | 28 kỹ năng chuẩn hóa (chủ yếu thuộc nhóm Software / Cloud / DevOps) |
| **Bi-Encoder (Stage 1 & 2)** | `BgeM3EncoderAdapter` (`BAAI/bge-m3`) | Đa ngôn ngữ, `dimension = 1024` cho mỗi trường (`skills`, `experience`, `role`) |
| **Vector Repository** | `FaissCandidateRepository` (`.faiss` + `.meta.json`) | Ghép nối 3 vector L2-normalized thành `3072` chiều trên `faiss.IndexIDMap2(IndexFlatIP)` |
| **Hybrid Scorer (Stage 2)** | `HybridScorer` (Pure Python Domain) | `skills_weight = 0.45`, `experience_weight = 0.35`, `role_weight = 0.20`<br>`skill_exact_weight = 0.50`, `nice_to_have_share = 0.15` |
| **Hard Constraints** | `ConstraintEvaluator` | `min_experience_penalty_floor = 0.30`, `education_mismatch_penalty = 0.90`, `missing_education_penalty = 0.95` |
| **Cross-Encoder (Stage 3)** | `BgeRerankerAdapter` (`BAAI/bge-reranker-v2-m3`) | `rerank_blend_weight = 0.35` *(chỉ kích hoạt nếu truyền cờ `--rerank`)* |

**Công thức chấm điểm đang áp dụng ở Domain:**
$$\text{TotalScore} = \left(0.45 \cdot S_{\text{skills}} + 0.35 \cdot S_{\text{exp}} + 0.20 \cdot S_{\text{role}}\right) \times P_{\text{constraints}}$$
*(Nếu bật `--rerank`, tổng có trọng số được pha trộn với điểm Cross-Encoder theo tỷ lệ `0.65 * weighted_sum + 0.35 * sigmoid(rerank_logit)` trước khi nhân hệ số phạt $P_{\text{constraints}}$).*

---

### 3. Bộ dữ liệu sử dụng (Dataset Overview)

#### 3.1. Tổng quan toàn bộ các tập dữ liệu hiện có trong `datasets/`
| Tập dữ liệu (Split) | Số lượng CV (`.jsonl`) | Số lượng JD (`.jsonl`) | Số cặp gán nhãn (`golden_eval`) | Trung bình cặp nhãn / JD | Số JD **không có** `grade >= 2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 636 | 280 | 6,325 | 22.6 | 33 / 280 (11.8%) |
| **Validate** | 390 | 36 | 813 | 22.6 | 6 / 36 (16.7%) |
| **Test (Đang chạy)** | **399** | **35** | **855** | **24.4** | **7 / 35 (20.0%)** |

#### 3.2. Phân bố nhãn độ phù hợp (`relevance_grade`) trên tập `test` (`855` cặp)
* **`grade = 0` (Không phù hợp / No Fit):** `246` cặp (`28.8%`)
* **`grade = 1` (Ít phù hợp / Low Relevance):** `184` cặp (`21.5%`)
* **`grade = 2` (Phù hợp / Partial–Good Fit — tính là Relevant):** `193` cặp (`22.6%`)
* **`grade = 3` (Rất phù hợp / Strong Fit — tính là Relevant):** `232` cặp (`27.1%`)
* **Độ phủ kiểm tra nhãn:** Tất cả `cv_id` trong `855` cặp đều nằm đủ trong `datasets/test/test_cvs.jsonl` (`0` CV bị khuyết dữ liệu gốc). Tuy nhiên trung bình mỗi JD chỉ được gán nhãn trên `24.4 / 399` CV (~`6.1%` kho test), nghĩa là **`93.9%` số CV trong kho là chưa được gán nhãn (unjudged)** đối với từng JD.

---

### 4. Lệnh thực thi (CLI Command)

Lệnh chạy đánh giá trên Google Colab (tương ứng cấu trúc tham số của `matching_engine evaluate` với `k = 100`):

```bash
python -m matching_engine evaluate \
  --dataset datasets/test/test_golden_eval_dataset.json \
  --jds datasets/test/test_jds.jsonl \
  --cvs datasets/test/test_cvs.jsonl \
  --k 100 \
  --output eval_test_report.json
```

> **Ghi chú cần xác nhận thêm từ phiên chạy Google Colab:**
> 1. **Cờ `--rerank`:** Lần chạy này đã bật `--rerank` (`BAAI/bge-reranker-v2-m3`) hay chỉ dừng ở Stage 2 (`bge-m3` + `HybridScorer`)?
> 2. **Trạng thái file `.faiss`:** Trước khi chạy lệnh trên, file mặc định `data/storage/candidates.faiss` trên Colab có còn chứa sẵn `5` CV từ bước test mẫu (`index --input data/sample_cvs.jsonl` trong `notebooks/resume-matching.ipynb`) hay các tập `train/validate` không, hay đã dùng `--index-path` sạch riêng cho `test_cvs.jsonl`?
> 3. **Tham số `--coarse-top-n`:** Để mặc định (`50`, tự động nâng lên `max(coarse_top_n, k, len(grade_map)) = 100` hoặc `111` trong `EvaluationService`) hay có truyền số lớn hơn (ví dụ `200` / `399`)?

---

### 5. Kết quả thực nghiệm & Ý nghĩa chỉ số (Evaluation Output)

#### 5.1. Quy ước tính 3 chỉ số trong `src/matching_engine/domain/scoring/metrics.py`
1. **`NDCG@100`:** Đo chất lượng sắp xếp thứ tự tổng thể trong Top 100 với trọng số hàm mũ $2^{rel_i} - 1$ giảm dần theo $\log_2(i + 1)$, chuẩn hóa theo thứ tự lý tưởng `IDCG@100`. Mọi CV có `grade >= 1` đều đóng góp điểm; mọi CV không nằm trong `grade_map` nhận `grade = 0`.
2. **`MRR` (Mean Reciprocal Rank):** Trung bình nghịch đảo vị trí ($1 / \text{rank}$) của ứng viên **đầu tiên đạt `grade >= 2`** trong Top 100.
3. **`Recall@100`:** Tỷ lệ ứng viên đạt **`grade >= 2`** xuất hiện trong Top 100 trên tổng số ứng viên có `grade >= 2` của JD đó trong tập nhãn.

#### 5.2. Bảng tổng hợp kết quả chung
| Chỉ số | Kết quả gốc (chia cho cả 35 JD) | Kết quả hiệu chỉnh trên 28 JD hợp lệ *(bỏ 7 JD không có `grade >= 2`)* | Nhận xét sơ bộ |
| :--- | :---: | :---: | :--- |
| **`Recall@100`** | **`0.5206`** (52.06%) | **`0.6508`** (65.08%) | Truy hồi được ~65% ứng viên phù hợp trên các JD có đáp án dương trong Top 100/399 CV. |
| **`NDCG@100`** | **`0.2559`** | **`0.3005`** *(trung bình trên 28 JD có dương)* | Thứ tự xếp hạng còn phân tán; nhiều ứng viên đúng bị đẩy xuống nửa dưới Top 100. |
| **`MRR`** | **`0.1745`** ($\approx$ hạng 5.7) | **`0.2181`** ($\approx$ hạng 4.6) | Phân cực mạnh giữa nhóm JD trúng ngay Top 1 và nhóm JD tụt xuống hạng 50–92. |

#### 5.3. Phân nhóm hiệu năng trên 35 JD
* **Nhóm xuất sắc (`RR = 1.0` — Top 1 đúng ngay, 4 JD):**
  * `JD_2026_0098` (`NDCG = 0.7868`, `Recall = 1.0`, 42 pairs — *Senior Accountant / Financial Analyst*)
  * `JD_2026_0019` (`NDCG = 0.6911`, `Recall = 0.913`, 30 pairs)
  * `JD_2026_0052` (`NDCG = 0.5023`, `Recall = 0.50`, 74 pairs)
  * `JD_2026_0090` (`NDCG = 0.3363`, `Recall = 0.3333`, 54 pairs)
* **Nhóm khá (`NDCG` từ `0.33` – `0.50`, `RR` từ `0.10` – `0.33`, 9 JD):**
  * `JD_2026_0195`, `0325`, `0009`, `0192`, `0266`, `0245`, `0351`, `0164`, `0287`.
* **Nhóm truy hồi đủ nhưng xếp hạng thấp (`Recall = 1.0` nhưng `RR < 0.10`, 6 JD):**
  * `JD_2026_0156` (`RR = 0.0909` - hạng 11), `0091` (`RR = 0.0667` - hạng 15), `0240` (`RR = 0.0179` - hạng 56), `0118` (`RR = 0.0118` - hạng 85), `0017` & `0158` (`RR = 0.0109` - hạng 92).
* **Nhóm có nhãn dương nhưng thất bại nặng (`Recall` thấp hoặc bằng `0`, 9 JD):**
  * Đặc biệt: `JD_2026_0127` (11 pairs, 3 dương $\rightarrow$ `Recall = 0`), `JD_2026_0209` (9 pairs, 2 dương $\rightarrow$ `Recall = 0`), `JD_2026_0328` (35 pairs, 27 dương $\rightarrow$ `Recall = 0.1111`, `NDCG = 0.0552`).
* **Nhóm JD rỗng nhãn dương trong Ground Truth (0 ứng viên `grade >= 2`, 7 JD):**
  * `JD_2026_0015`, `0073`, `0126`, `0168`, `0172`, `0286`, `0327` $\rightarrow$ Tất cả đều bị gán cứng `RR = 0.0` và `Recall = 0.0`.

<details>
<summary><b>Xem toàn bộ JSON Output gốc của lần chạy (35 JDs)</b></summary>

```json
{
  "k": 100,
  "num_queries": 35,
  "num_pairs": 855,
  "metrics": {
    "ndcg@100": 0.2559,
    "mrr": 0.1745,
    "recall@100": 0.5206
  },
  "per_jd_results": [
    {"jd_id": "JD_2026_0009", "ndcg_at_k": 0.4246, "reciprocal_rank": 0.125, "recall_at_k": 0.5, "evaluated_pairs": 111},
    {"jd_id": "JD_2026_0015", "ndcg_at_k": 0.0, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 7},
    {"jd_id": "JD_2026_0017", "ndcg_at_k": 0.1736, "reciprocal_rank": 0.0109, "recall_at_k": 1.0, "evaluated_pairs": 10},
    {"jd_id": "JD_2026_0019", "ndcg_at_k": 0.6911, "reciprocal_rank": 1.0, "recall_at_k": 0.913, "evaluated_pairs": 30},
    {"jd_id": "JD_2026_0052", "ndcg_at_k": 0.5023, "reciprocal_rank": 1.0, "recall_at_k": 0.5, "evaluated_pairs": 74},
    {"jd_id": "JD_2026_0073", "ndcg_at_k": 0.1168, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 6},
    {"jd_id": "JD_2026_0077", "ndcg_at_k": 0.1611, "reciprocal_rank": 0.0417, "recall_at_k": 0.3571, "evaluated_pairs": 23},
    {"jd_id": "JD_2026_0090", "ndcg_at_k": 0.3363, "reciprocal_rank": 1.0, "recall_at_k": 0.3333, "evaluated_pairs": 54},
    {"jd_id": "JD_2026_0091", "ndcg_at_k": 0.2425, "reciprocal_rank": 0.0667, "recall_at_k": 1.0, "evaluated_pairs": 9},
    {"jd_id": "JD_2026_0098", "ndcg_at_k": 0.7868, "reciprocal_rank": 1.0, "recall_at_k": 1.0, "evaluated_pairs": 42},
    {"jd_id": "JD_2026_0118", "ndcg_at_k": 0.1681, "reciprocal_rank": 0.0118, "recall_at_k": 1.0, "evaluated_pairs": 8},
    {"jd_id": "JD_2026_0126", "ndcg_at_k": 0.1458, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 4},
    {"jd_id": "JD_2026_0127", "ndcg_at_k": 0.0, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 11},
    {"jd_id": "JD_2026_0156", "ndcg_at_k": 0.2431, "reciprocal_rank": 0.0909, "recall_at_k": 1.0, "evaluated_pairs": 3},
    {"jd_id": "JD_2026_0158", "ndcg_at_k": 0.1891, "reciprocal_rank": 0.0109, "recall_at_k": 1.0, "evaluated_pairs": 8},
    {"jd_id": "JD_2026_0164", "ndcg_at_k": 0.333, "reciprocal_rank": 0.1, "recall_at_k": 0.6429, "evaluated_pairs": 25},
    {"jd_id": "JD_2026_0168", "ndcg_at_k": 0.1397, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 6},
    {"jd_id": "JD_2026_0172", "ndcg_at_k": 0.0, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 5},
    {"jd_id": "JD_2026_0192", "ndcg_at_k": 0.4138, "reciprocal_rank": 0.1667, "recall_at_k": 0.7333, "evaluated_pairs": 22},
    {"jd_id": "JD_2026_0195", "ndcg_at_k": 0.5032, "reciprocal_rank": 0.25, "recall_at_k": 0.9091, "evaluated_pairs": 20},
    {"jd_id": "JD_2026_0209", "ndcg_at_k": 0.0, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 9},
    {"jd_id": "JD_2026_0210", "ndcg_at_k": 0.2875, "reciprocal_rank": 0.125, "recall_at_k": 0.5185, "evaluated_pairs": 35},
    {"jd_id": "JD_2026_0229", "ndcg_at_k": 0.1077, "reciprocal_rank": 0.0357, "recall_at_k": 0.2308, "evaluated_pairs": 20},
    {"jd_id": "JD_2026_0240", "ndcg_at_k": 0.1979, "reciprocal_rank": 0.0179, "recall_at_k": 1.0, "evaluated_pairs": 12},
    {"jd_id": "JD_2026_0245", "ndcg_at_k": 0.3733, "reciprocal_rank": 0.2, "recall_at_k": 0.6, "evaluated_pairs": 60},
    {"jd_id": "JD_2026_0248", "ndcg_at_k": 0.2715, "reciprocal_rank": 0.0323, "recall_at_k": 0.8333, "evaluated_pairs": 11},
    {"jd_id": "JD_2026_0266", "ndcg_at_k": 0.3995, "reciprocal_rank": 0.1429, "recall_at_k": 0.8, "evaluated_pairs": 16},
    {"jd_id": "JD_2026_0286", "ndcg_at_k": 0.0, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 5},
    {"jd_id": "JD_2026_0287", "ndcg_at_k": 0.2339, "reciprocal_rank": 0.3333, "recall_at_k": 0.25, "evaluated_pairs": 69},
    {"jd_id": "JD_2026_0295", "ndcg_at_k": 0.2991, "reciprocal_rank": 0.1111, "recall_at_k": 1.0, "evaluated_pairs": 7},
    {"jd_id": "JD_2026_0325", "ndcg_at_k": 0.4348, "reciprocal_rank": 0.1429, "recall_at_k": 1.0, "evaluated_pairs": 25},
    {"jd_id": "JD_2026_0327", "ndcg_at_k": 0.1533, "reciprocal_rank": 0.0, "recall_at_k": 0.0, "evaluated_pairs": 2},
    {"jd_id": "JD_2026_0328", "ndcg_at_k": 0.0552, "reciprocal_rank": 0.0145, "recall_at_k": 0.1111, "evaluated_pairs": 35},
    {"jd_id": "JD_2026_0342", "ndcg_at_k": 0.2125, "reciprocal_rank": 0.027, "recall_at_k": 0.4583, "evaluated_pairs": 27},
    {"jd_id": "JD_2026_0351", "ndcg_at_k": 0.3609, "reciprocal_rank": 0.05, "recall_at_k": 0.5294, "evaluated_pairs": 44}
  ]
}
```
</details>

---

### 6. Phân tích chuyên sâu sau thực nghiệm (Root-Cause Analysis)

Qua đối chiếu trực tiếp dữ liệu và mã nguồn, các chỉ số đang bị kéo thấp hơn đáng kể so với chất lượng thực của thuật toán bởi **4 nguyên nhân cốt lõi**:

#### 6.1. Sai số trung bình do các JD không có ứng viên dương (`20%` tập Test)
* **Hiện tượng:** Các JD `0073`, `0126`, `0168`, `0327` có `ndcg_at_k > 0` (`0.1168` – `0.1533`) nhưng `recall_at_k = 0.0` và `reciprocal_rank = 0.0`.
* **Giải thích kỹ thuật:** 7 JD (`0015`, `0073`, `0126`, `0168`, `0172`, `0286`, `0327`) chỉ chứa các cặp nhãn `grade = 0` và `grade = 1` trong `test_golden_eval_dataset.json`. Hàm `ndcg_at_k` vẫn cộng điểm cho `grade = 1`, trong khi `recall_at_k` và `reciprocal_rank` lọc theo `grade >= 2` nên tập `relevant_ids` rỗng và trả về `0.0`. Việc `EvaluationService` chia đều tổng điểm cho cả `35` queries làm trần tối đa của `MRR` và `Recall@K` trên tập `test` bị khóa cứng ở `28/35 = 0.80` (tương tự tập `validate` cũng bị mất `6/36 = 16.7%` và `train` mất `33/280 = 11.8%`).

#### 6.2. Hiệu ứng "Unjudged Candidates" (Sparse Pooling vs Full-Corpus Search)
* **Hiện tượng:** Rất nhiều JD có `Recall@100 = 1.0` nhưng `RR` rơi xuống `0.0109` – `0.0179` (hạng 56–92), hoặc `JD_2026_0328` sập cả 3 chỉ số.
* **Giải thích kỹ thuật:** `MatchingService` truy vấn trên toàn bộ `399` CV của kho test, nhưng trung bình mỗi JD chỉ có `~24` CV được gán nhãn. Mọi CV thuộc `~375` hồ sơ chưa gán nhãn còn lại khi lọt vào Top-K đều nhận `grade = 0`.
* **Case study điển hình (`JD_2026_0328`):**
  * Yêu cầu JD: `role_title = "Business / Systems Analyst"`, `must_have_skills = ["FinTech"]`, `min_experience_years = 3.0`.
  * Trong kho `test_cvs.jsonl` (399 CV) thực tế có **36 CV sở hữu kỹ năng `FinTech`**, bao gồm **2 CV khớp hoàn hảo cả vai trò `Business / Systems Analyst` lẫn `FinTech`**.
  * Tuy nhiên, trong 35 cặp nhãn của `JD_2026_0328`, **0/2 CV lý tưởng trên được đưa vào gán nhãn**, và chỉ có **3/36 CV có `FinTech`** nằm trong Ground Truth (trùng khớp với con số `Recall@100 = 3/27 = 0.1111`!).
  * Khi `HybridScorer` hoạt động đúng thiết kế — đẩy 36 CV thực sự có `FinTech` lên Top đầu — thì 33/36 CV đó bị bộ chấm `evaluate` quy thành `grade = 0` do thiếu nhãn, đẩy các cặp trong Ground Truth tụt hạng sâu.

#### 6.3. Nhiễu nhãn (Label Noise) mâu thuẫn với Hard Constraints trong Golden Dataset
Kiểm tra chi tiết các cặp nhãn dương bị rớt khỏi Top 100 cho thấy dữ liệu Ground Truth (sinh/làm giàu tự động trước đó) đang tồn tại mâu thuẫn giữa nội dung CV/JD và điểm `relevance_grade`:
* **Ca `JD_2026_0209`** (*Enterprise Specialist / Analyst*, bắt buộc `JIRA, Salesforce, Agile`, tối thiểu `7.0` năm KN):
  * `CV_0134` (*Senior Backend Software Engineer*, **thiếu cả 3 kỹ năng `JIRA, Salesforce, Agile`**) lại mang nhãn `relevance_grade = 3`.
  * `CV_0145` (*Senior Backend Software Engineer*, chỉ có **`4.0` năm KN < `7.0` năm**, thiếu `JIRA, Salesforce`) cũng mang nhãn `relevance_grade = 3`.
* **Ca `JD_2026_0127`** (*Business / Systems Analyst*, bắt buộc `Business Analysis, Payroll`):
  * 2/3 CV mang nhãn `grade = 2` (`CV_0134`, `CV_0173`) hoàn toàn không có cả `Business Analysis` lẫn `Payroll`.
* **Ca `JD_2026_0328`** (*Business / Systems Analyst*, bắt buộc `FinTech`, tối thiểu `3.0` năm KN):
  * `CV_0038` (*Senior QA*, không có `FinTech`) và `CV_0096` (*Software Engineer*, `1.0` năm KN, không có `FinTech`) vẫn được gán `relevance_grade = 3` (`overall_score = 0.88`, `skills_match = 0.83`).
* Do `HybridScorer` tính `exact_skill_score = 0` khi trượt toàn bộ `must_have_skills` và `ConstraintEvaluator` nhân phạt tỷ lệ năm kinh nghiệm thiếu, Engine chấm các CV nhiễu này điểm thấp (hợp lý về mặt tuyển dụng thực tế nhưng ngược với nhãn nhiễu).

#### 6.4. Độ phủ của `skill_taxonomy.json` và thiết lập ngưỡng `K`
* **Taxonomy chưa phủ hết đa ngành:** `data/skill_taxonomy.json` hiện mới định nghĩa **28 kỹ năng thuộc mảng Software/DevOps**, trong khi tập JD trải rộng sang *Accounting, Payroll, Audit, FinTech, Business Analysis, CRM/Salesforce, QA*. Các biến thể từ khóa ở những ngành này chưa được gom nhóm chuẩn hóa trước khi khớp chính xác (`exact_skill_score`).
* **Ngưỡng đánh giá `k = 100`:** Với kho `399` CV, `k = 100` phù hợp để đánh giá độ phủ tầng Retrieval (`Recall@100`), nhưng quá rộng để phản ánh trải nghiệm nhà tuyển dụng ở tầng Ranking (cần đo thêm `NDCG@5`, `NDCG@10`, `NDCG@20`).

---

### 7. Kế hoạch hành động tiếp theo (Actionable Next Steps)

1. **Nâng cấp giao thức đánh giá trong `EvaluationService`:**
   * Loại các JD không có ứng viên đạt `min_relevant_grade` khỏi mẫu số khi tính trung bình `MRR` và `Recall@K` (hoặc báo cáo tách bạch `num_queries` và `num_queries_with_positives`) để loại bỏ sai số trần `20%`.
   * Bổ sung tùy chọn đánh giá **Judged-Only Ranking (`--judged-only`)** song song với **Full-Corpus Retrieval**:
     * *Full-Corpus* (trên toàn bộ 399 CV): Dùng để báo cáo `Recall@50`, `Recall@100`.
     * *Judged-Only* (chỉ xếp hạng các CV có nhãn trong `grade_map` của từng JD): Dùng để đo chính xác `NDCG@5`, `NDCG@10`, `MRR` của thuật toán chấm điểm mà không bị nhiễu bởi `93.9%` CV chưa gán nhãn.
   * Luôn truyền `--index-path` riêng cho từng tập (`validate_only.faiss`, `test_only.faiss`) để tránh cộng dồn CV giữa các lần chạy.

2. **Kiểm tra & làm sạch dữ liệu Golden Dataset (Data Hygiene):**
   * Rà soát lại quy tắc sinh nhãn cho các cặp có `relevance_grade >= 2` nhưng vi phạm nghiêm trọng `must_have_skills` và `min_experience_years` (đặc biệt ở cả 3 tập `train`, `validate`, `test`), hoặc bổ sung nhãn cho các CV thực sự khớp trong kho (pooling top candidates).

3. **Mở rộng `skill_taxonomy.json` & Tinh chỉnh trọng số trên tập `validate`:**
   * Bổ sung từ đồng nghĩa cho các miền nghiệp vụ xuất hiện trong dataset (*Business Analysis, Finance/Accounting, Payroll, CRM/ERP, Data/BI, QA Testing*).
   * Dùng tập `datasets/validate/` để tune bộ trọng số (`skills_weight`, `experience_weight`, `role_weight`, `skill_exact_weight`, `rerank_blend_weight`), giữ nguyên tập `test` chỉ để chốt điểm cuối.

4. **Thực hiện Ablation Study (Bảng thực nghiệm cốt lõi cho báo cáo KLTN):**
   Chạy thống nhất trên cùng giao thức ở các mốc `K = 5, 10, 20, 100` qua 4 cấu hình:
   * **Config A (Lexical Baseline):** `encoder = hashing`
   * **Config B (Semantic Bi-Encoder Only):** `encoder = bge-m3` (tắt exact skill & hard constraints)
   * **Config C (Proposed Stage 2 — Hybrid + Constraints):** `bge-m3` + `SkillNormalizer` + `HybridScorer` + `ConstraintEvaluator`
   * **Config D (Proposed Stage 3 — Full Pipeline + Reranker):** Config C + `--rerank` (`BAAI/bge-reranker-v2-m3`)

---

## Mẫu ghi nhận cho các lần chạy tiếp theo (Template)

```markdown
## Entry #02 — <Tên thực nghiệm>
* **Ngày ghi nhận:** YYYY-MM-DD | **Giai đoạn / Commit:** ...
* **Thay đổi so với Entry trước:** (Ví dụ: Bật `--rerank`, tách `--judged-only`, mở rộng taxonomy...)
* **Dataset & Lệnh chạy:** ...
* **Kết quả (`K = 10 / 100`):** `NDCG@10 = ...`, `MRR = ...`, `Recall@100 = ...`
* **Nhận xét & Bước tiếp theo:** ...
```
