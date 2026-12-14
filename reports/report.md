# Báo cáo cuối kỳ: Dự đoán hủy đặt phòng khách sạn — hệ thống MLOps

Khung báo cáo (task 2.1.1). Mỗi mục ghi người viết, các ý cần có và tư liệu đã có sẵn trong repo. Người viết thay
phần gạch đầu dòng bằng nội dung, giữ nguyên thứ tự mục. Hình đặt trong `reports/figures/`, chèn bằng đường dẫn
tương đối. Task 2.1.3 (đối chiếu checklist) và 2.1.4 (review chéo) dùng chính file này.

| Mục | Người viết | Review chéo |
|---|---|---|
| 1. Giới thiệu, 4. Kiến trúc, 9. CI/CD, 11. Đối chiếu checklist | Quân | Đức |
| 2. Dữ liệu, 7.1 Drift | Nhật Anh | Tùng |
| 3. Mô hình và huấn luyện | Tùng | Nhật Anh |
| 5. Serving | Đức | Quang |
| 6. Frontend và chất lượng | Quang | Quân |
| 7.2 Prometheus và Grafana, 8. Huấn luyện liên tục | Quân (8.2: Tùng, 8.3: Nhật Anh) | Đức |
| 10. Kết quả demo, 12. Kết luận | Cả nhóm (Quân tổng hợp) | — |

## 1. Giới thiệu

*Người viết: Quân*

- Bài toán: dự đoán một đặt phòng có bị hủy hay không tại thời điểm xác nhận; giá trị cho khách sạn (overbooking,
  chính sách đặt cọc).
- Mục tiêu môn học: vận hành mô hình như một hệ thống — tái lập, tự động hóa, triển khai, giám sát, huấn luyện lại.
- Phạm vi: chạy local bằng docker compose, không triển khai cloud; dịch vụ dùng chung DagsHub.
- Tư liệu: `README.md` mục 1–2.

## 2. Dữ liệu

*Người viết: Nhật Anh*

- 2.1 Nguồn và mô tả: Hotel booking demand (Kaggle), 119 390 dòng, 2015-07 → 2017-08, City Hotel và Resort Hotel.
- 2.2 Làm sạch và chống rò rỉ nhãn: bỏ `reservation_status*`, xử lý giá trị thiếu, 185 dòng bị loại (số liệu trong
  `tests/test_data.py`).
- 2.3 Chia theo thời gian: train 07/2015–12/2016 (78 586), test 01–04/2017 (18 442), production holdout 05–08/2017
  (22 177) dùng để replay.
- 2.4 Version dữ liệu: DVC pipeline `prepare → validate → drift`, remote DagsHub và SeaweedFS.
- 2.5 Kiểm tra dữ liệu: schema pandera theo từng split (`src/hotel_booking/validation.py`,
  `reports/data_validation.json`).
- Tư liệu: `notebooks/01_data_understanding_and_eda.ipynb`, `notebooks/02_data_preprocessing.ipynb`, `dvc.yaml`.
- Hình cần có: phân bố nhãn theo tháng, sơ đồ chia dữ liệu theo thời gian.

## 3. Mô hình và huấn luyện

*Người viết: Tùng*

- 3.1 Mô hình champion từ IT3190: ensemble Random Forest + XGBoost + LightGBM, trọng số ưu tiên dữ liệu gần; CV theo
  quý, ROC-AUC test 0,865 (`reports/it3190_model_card.json`, `notebooks/03_model_training.ipynb`).
- 3.2 Chuyển sang repo: `build_from_spec`, kết quả tái lập trong 0,005 (`tests/test_it3190_reproduction.py`).
- 3.3 Pipeline huấn luyện: Hydra config, `train.py`/`evaluate.py`, seed cố định.
- 3.4 Theo dõi thí nghiệm: MLflow (params, metrics, artifact, model card), Optuna lồng trong MLflow.
- 3.5 Model Registry: alias `champion`/`challenger`, `retrain()` và cổng so sánh `promotion.min_delta`.
- 3.6 Profiling huấn luyện và tiền xử lý (Quang viết đoạn này): `reports/profiling.md`.
- Hình cần có: ảnh chụp MLflow UI (danh sách run, so sánh, Registry), bảng kết quả Optuna.

## 4. Kiến trúc hệ thống

*Người viết: Quân*

- Sơ đồ: `reports/figures/architecture.png` (bản sửa: `architecture.excalidraw`).
- Danh sách service trong docker compose, cổng, cách các service gọi nhau: `docs/source/contracts.md` C11.
- Các "hợp đồng" giữa module (C1–C14) và lý do cần chúng khi 5 người làm song song.
- Quyết định đáng nêu: DagsHub để dùng chung, SeaweedFS thay MinIO (MinIO ngừng phát hành image), Airflow không cài
  dependency dự án.

## 5. Serving

*Người viết: Đức*

Serving đưa mô hình thành một dịch vụ dự đoán dùng được trong hệ thống: nhận bản ghi đặt phòng thô qua REST, dùng
đúng pipeline đã train, đổi mô hình mà không dừng dịch vụ, chạy nhanh hơn bằng ONNX và để lại dữ liệu cho giám sát
(metrics, log input/output) cũng như cho vòng huấn luyện lại. Mã nguồn nằm trong `src/hotel_booking/` (`api.py`,
`schemas.py`, `loader.py`, `onnx_export.py`, `monitoring.py`, `prediction_log.py`, `replay.py`); các quy ước dùng
chung với module khác nằm trong `docs/source/contracts.md` (C1, C2, C4, C6–C10, C12).

### 5.1 FastAPI và schema đầu vào

| Endpoint | Vai trò |
|---|---|
| `GET /health` | Trạng thái, mô hình đã nạp chưa, `model_version`, có ghi log hay không |
| `POST /predict` | Dự đoán một đặt phòng |
| `POST /predict/batch` | Dự đoán 1–10 000 đặt phòng, giữ đúng thứ tự |
| `POST /reload` | Nạp lại mô hình từ nguồn (mục 5.2) |
| `GET /metrics` | Metrics Prometheus (mục 7.2) |

- Đầu vào là model pydantic `Booking` gồm đúng 26 cột `config.MODEL_INPUT_COLUMNS` biết được tại thời điểm đặt phòng;
  các cột rò rỉ nhãn (`reservation_status*`) và cột chỉ biết sau khi đặt không có trong schema, trường lạ bị từ chối.
  Sai kiểu, thiếu cột hay giá trị không thể có (ngày 32, `lead_time` âm) trả `422` kèm tên cột.
- Giá trị đúng định dạng nhưng chưa gặp trong train (category mới, số ngoài khoảng train) **vẫn được dự đoán** và
  được báo trong trường `warnings` của response (dùng `data.validate_inputs`). Từ chối những giá trị này sẽ che mất
  đúng loại thay đổi mà giám sát drift cần thấy.
- Response trả xác suất hủy (`predict_proba[:, 1]`), quyết định theo ngưỡng của model card, ngưỡng và `model_version`.
- `rooms_in_booking` bỏ trống thì được đếm từ các bản ghi giống hệt nhau trong cùng request, đúng như cách tính lúc
  train (`data.add_group_size`), nên dữ liệu lúc phục vụ không lệch với lúc huấn luyện.
- Contract C1 và các JSON mẫu (`docs/examples/`) có từ đầu dự án để Frontend, load test và replay làm song song mà không
  phải chờ API xong.

### 5.2 Nạp mô hình và thay mô hình không dừng dịch vụ

Mô hình được nạp qua một interface `ModelSource`, chọn bằng biến môi trường `MODEL_SOURCE`:

| Nguồn | Nạp từ | Kiểm tra |
|---|---|---|
| `file` (mặc định) | `models/model.joblib` + `model_card.json` (C2) | Card ghi `artifact_sha256`; API hash và nạp cùng một lượt đọc file nên không bao giờ phục vụ một model đang ghi dở cùng card của model khác |
| `mlflow` | Version đang giữ alias `champion` của `hotel-booking-cancellation` trên MLflow Registry (C6) | Ngưỡng và schema lấy từ `model_card.json` của run nguồn; `model_version` có dạng `hotel-booking-cancellation/<version>` |

- `POST /reload` nạp lại từ nguồn mà không khởi động lại container. Nạp thất bại (thiếu file, sai checksum, alias chưa
  có, MLflow không trả lời) trả `503` và **giữ mô hình cũ**; hai lệnh reload cùng lúc chạy lần lượt; có thể bắt buộc
  header `X-Reload-Token` (C7).
- `model_version` có trong mọi response, trong metric `api_model_info` và trong log, nên luôn biết một dự đoán do mô
  hình nào tạo ra.
- Đã chạy thử với MLflow server thật: Training đăng ký v1 → promote → API phục vụ `hotel-booking-cancellation/1` →
  `retrain` promote v2 → `POST /reload` → API chuyển sang `/2` mà không gián đoạn.

### 5.3 ONNX

`BookingFeatureBuilder` là code pandas nên vẫn chạy bằng Python; phần sau nó (impute, log1p, scale, one-hot, bộ phân
loại) được export thành đồ thị ONNX và chạy bằng ONNX Runtime khi đặt `MODEL_BACKEND=onnx`. Champion được export mỗi
thành viên (Random Forest, XGBoost, LightGBM) thành một đồ thị rồi lấy trung bình như `AveragingClassifier`.

skl2onnx không tự chuyển được pipeline của dự án, nên phải viết thêm:

- converter cho bước `log1p_nonnegative` (hàm tự viết trong `FunctionTransformer`): `log(1 + max(x, 0))`;
- converter cho `OneHotEncoder` có category hiếm (`min_frequency=30`, `handle_unknown="infrequent_if_exist"`), tính
  năng skl2onnx chưa hỗ trợ: mỗi cột qua một `LabelEncoder` (category → cột đầu ra, category hiếm và category chưa gặp
  về cột "infrequent"), so với chỉ số cột rồi ghép lại;
- đăng ký converter LightGBM và XGBoost của `onnxmltools`; tên feature của XGBoost và imputer cột chữ được chỉnh trên
  bản sao để converter chấp nhận, mô hình gốc không đổi.

Khi export, xác suất ONNX được so với scikit-learn: trên 5 000 dòng test thật lệch tối đa 1,42·10⁻⁷ (Logistic
Regression) và 2,84·10⁻⁷ (champion), nên hai backend cho cùng quyết định. Model card ghi danh sách đồ thị kèm `sha256`;
API từ chối nạp đồ thị không khớp.

**Bảng 5.1 – joblib và ONNX trên `test.csv` thật** (laptop Windows 11, CPU 8 luồng; thời gian gọi mô hình gồm tạo đặc
trưng và suy luận, không gồm HTTP; chi tiết và cách chạy lại trong `reports/serving_benchmark.md`):

| Mô hình | Backend | 1 bản ghi p50 (ms) | 1 bản ghi p95 (ms) | Lô 1000 p50 (ms) | Bản ghi/giây | Artifact (MB) |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | joblib | 28,8 | 42,3 | 41,8 | 23 945 | 0,027 |
| Logistic Regression | ONNX | 19,1 | 26,0 | 30,1 | 33 207 | 0,015 |
| Champion | joblib | 169,7 | 312,7 | 231,8 | 4 314 | 70,4 |
| Champion | ONNX | 110,9 | 168,5 | 142,7 | 7 007 | 34,7 |

Với champion, ONNX giảm độ trễ một bản ghi khoảng 35 % (p95 giảm gần một nửa), tăng thông lượng theo lô khoảng 1,6
lần và giảm một nửa kích thước phần suy luận. Với Logistic Regression thời gian chủ yếu nằm ở bước tạo đặc trưng bằng
pandas, chạy giống nhau ở cả hai backend, nên ONNX chỉ nhanh hơn khoảng một phần ba. Đánh đổi: converter phải được cập
nhật khi bước tiền xử lý thay đổi (`tests/test_onnx.py` báo ngay nếu hai backend lệch nhau). Backend ONNX hiện chỉ dùng
với nguồn file, vì version trong Registry chưa chứa đồ thị ONNX.

### 5.4 Log dự đoán và nhãn trễ

- Khi có `DATABASE_URL`, mỗi đặt phòng được chấm ghi một dòng vào bảng `prediction_logs` của PostgreSQL (C9): input
  đúng như mô hình nhận (JSONB), xác suất, ngưỡng, quyết định, `model_version`, backend, độ trễ, cảnh báo, cùng
  `booking_id` và `replay_month` nếu client gửi kèm. Việc ghi chạy trong background task **sau khi đã trả response**,
  nên không làm chậm request; ghi lỗi chỉ tăng metric `api_prediction_log_errors_total`, request vẫn thành công. API
  tự tạo bảng còn thiếu lúc khởi động.
- Script replay (`replay.py`) phát lại các đặt phòng 01–08/2017 theo từng tháng vào `/predict/batch`, tốc độ cấu hình
  được. Nhãn thật của tháng M chỉ được ghi vào bảng `labels` **sau khi** đã phát xong tháng M, mô phỏng độ trễ giữa lúc
  dự đoán và lúc biết khách có hủy hay không.
- Drift service (mục 7.1) đọc `prediction_logs` theo `replay_month` để so với dữ liệu train; Training dùng log nối với
  `labels` để lấy dữ liệu có nhãn khi retrain (truy vấn mẫu trong `docs/examples/sql/queries.sql`). Đã chạy thử trên
  `docker-compose.yml`: replay hai tháng ghi 1 497 dòng log, drift service đọc đúng từng tháng.

### 5.5 Docker image và GHCR

- `dockerfiles/api.dockerfile` dựa trên `python:3.12-slim-bookworm` (có `libgomp1` cho LightGBM/XGBoost), build
  multi-stage với `uv sync --frozen --no-dev` để image chỉ chứa dependency chính đã khóa trong `uv.lock`. Container chạy
  bằng user không phải root và có healthcheck gọi `/health`.
- Mô hình không đóng gói trong image: với nguồn file, `./models` được mount chỉ đọc vào `/app/models`; với nguồn
  MLflow, API tải model từ Registry. Nhờ đó cùng một image phục vụ được mọi version mà không phải build lại.
- Workflow `Docker images` build image `api` và `train` trên mỗi pull request đụng tới `dockerfiles/`, và đẩy lên GHCR
  (`ghcr.io/<owner>/it5414-group7-mlops-api`, tag theo commit và `latest`) khi merge vào `main` (mục 9).

**Kiểm thử:** 61 test riêng cho phần Serving (API, metrics, reload, ONNX, nguồn MLflow, log dự đoán, replay) chạy trên
CI với Ubuntu, Windows và macOS Intel, bằng dữ liệu tổng hợp nên không cần dữ liệu thật; trên runner Intel macOS không có
`onnxruntime`, các test ONNX tự bỏ qua.

**Hạn chế:** tạo đặc trưng bằng pandas giới hạn độ trễ một bản ghi; ONNX chưa phục vụ được từ Registry; `/predict` chưa
có xác thực vì hệ thống chỉ chạy local.

Hình cần bổ sung: ảnh Swagger UI `/docs` (Hình 5.1) và ảnh panel Serving trên dashboard Grafana khi replay (dùng chung
với mục 7.2).

## 6. Frontend và chất lượng

*Người viết: Quang*

- 6.1 Streamlit: form một booking, upload CSV, xử lý lỗi khi API không phản hồi.
- 6.2 Độ bền mô hình: ROC-AUC theo tháng 2017 và khi đổi khách sạn (`reports/durability.md`,
  `reports/figures/durability_*.png`).
- 6.3 Load test Locust: joblib so với ONNX qua HTTP (task 1.5.9).
- 6.4 Workflow khi dữ liệu thay đổi.
- Hình cần có: ảnh chụp giao diện Streamlit.

## 7. Giám sát

### 7.1 Data drift

*Người viết: Nhật Anh*

- Báo cáo Evidently train so với từng tháng 2017 và City → Resort Hotel (`reports/drift.md`).
- Drift service đọc log dự đoán, endpoint `/drift`, metrics cho Prometheus (C14).

### 7.2 Prometheus, Grafana và cảnh báo

*Người viết: Quân*

- Metrics của API (C10) và của drift service; Prometheus scrape, 5 luật cảnh báo (`monitoring/prometheus/alerts.yml`).
- Dashboard `monitoring/grafana/dashboards/hotel-booking.json`.
- Hình cần có: dashboard khi replay, cảnh báo `DataDrift` và `ApiDown` đang bật.

## 8. Huấn luyện liên tục

- 8.1 Airflow 3 trong docker compose, kiểm tra DAG trên CI (Quân).
- 8.2 DAG `retrain` (Tùng).
- 8.3 DAG `monitor_drift`: ngưỡng `drift_share_threshold`, mỗi tháng kích hoạt tối đa một lần (Nhật Anh).
- Hình cần có: Airflow UI với một lần `retrain` do `monitor_drift` kích hoạt.

## 9. CI/CD

*Người viết: Quân*

- Workflow: Unit Tests (Ubuntu, Windows, macOS), Code linting, Data changed, CML, Airflow DAGs, Docker images → GHCR.
- Quy trình nhánh, pre-commit, Dependabot (`CONTRIBUTING.md`).
- Hình cần có: một comment CML trên PR, danh sách workflow xanh.

## 10. Kết quả demo

*Cả nhóm, Quân tổng hợp*

- Kịch bản vòng khép kín (task 1.7.4): replay 2017 → drift → retrain → promote → API dùng champion mới (`docs/demo_checklist.md`).
- Video demo dự phòng: https://youtu.be/DPpFxOSadKs
- Số liệu thực tế: ROC-AUC trước và sau retrain, `drift_share` từng tháng, thời gian một vòng.

## 11. Đối chiếu yêu cầu và checklist

*Người viết: Quân (task 2.1.3)*

- Bảng yêu cầu → nơi đáp ứng trong repo; mục không áp dụng và lý do (huấn luyện phân tán, PyTorch Lightning).

## 12. Kết luận

*Cả nhóm*

- Kết quả đạt được, hạn chế, hướng phát triển.

## Phụ lục

- Phân công: `README.md` mục 8.
- Cách chạy lại toàn bộ: `README.md` mục 5.
