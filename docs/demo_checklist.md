# Checklist demo vòng khép kín (Contract C13)

> Kịch bản demo live và quay video dự phòng 3–5 phút cho bài thuyết trình môn IT5414 (Slide 12).
> Toàn bộ chạy local bằng `docker compose`, không phụ thuộc Internet sau khi build image.
> **Video demo vòng khép kín:** https://youtu.be/DPpFxOSadKs

## 1. Chuẩn bị trước khi demo / quay video

1. Đóng bớt tab trình duyệt và ứng dụng nặng (khuyến nghị còn trống >= 6–8 GB RAM cho Docker).
2. Kiểm tra dữ liệu đã xử lý có sẵn trong `data/processed/` (`train.csv`, `test.csv`, `production_holdout.csv`). Nếu chưa:
   ```powershell
   uv run invoke preprocess-data
   ```
3. Mở sẵn 5 tab trình duyệt theo đúng thứ tự trình bày:
   - Tab 1 — Streamlit: `http://localhost:8501`
   - Tab 2 — MLflow UI: `http://localhost:5000`
   - Tab 3 — Airflow UI: `http://localhost:8080`
   - Tab 4 — Grafana Dashboard: `http://localhost:3000`
   - Tab 5 — Prometheus Alerts: `http://localhost:9090/alerts`

## 2. Reset sạch và khởi chạy hệ thống (~1 phút nếu đã build image)

```powershell
# (Chỉ chạy khi muốn reset trắng dữ liệu PostgreSQL / MLflow / Airflow cho lần quay mới)
docker compose down -v

# Khởi chạy full stack với MLflow Model Registry và chu kỳ check drift ngắn (2 phút/lần)
$env:MODEL_SOURCE = "mlflow"
$env:MONITOR_DRIFT_SCHEDULE = "*/2 * * * *"
$env:RETRAIN_SCHEDULE = "none"
docker compose up -d
docker compose ps   # chờ tất cả service báo healthy
```

## 3. Các bước demo theo trình tự (3–5 phút)

### Bước A — Nạp `champion` v1 và dự đoán trên Streamlit (~45 giây)

```powershell
# Tạo champion v1 (baseline Logistic Regression) và reload API
Invoke-RestMethod -Method Post -Uri http://localhost:8002/retrain `
  -ContentType "application/json" `
  -Body '{"reason":"init","overrides":["model=logreg"]}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/reload
Invoke-RestMethod -Uri http://localhost:8000/health
```

- **Kết quả cần thấy:**
  - `GET /health` trả `"model_loaded": true`, `"model_version": "hotel-booking-cancellation/1"`.
  - **Tab 1 (Streamlit):** sidebar hiện xanh `API sẵn sàng · model hotel-booking-cancellation/1`; bấm **Dự báo** ra xác suất hủy.
  - **Tab 2 (MLflow → Models):** hiện `Version 1` gắn alias `@champion`.

### Bước B — Bật DAG giám sát & huấn luyện lại trên Airflow (~20 giây)

- Trên **Tab 3 (Airflow UI)**, bật công tắc **Unpause** cho `monitor_drift` và `retrain` (hoặc chạy lệnh):
  ```powershell
  docker compose exec -T airflow-apiserver airflow dags unpause monitor_drift
  docker compose exec -T airflow-apiserver airflow dags unpause retrain
  ```

### Bước C — Replay dữ liệu holdout `05–07/2017` để tạo drift (~45 giây)

```powershell
# Chạy replay ngay trong mạng Docker để ghi prediction_logs và mở nhãn vào PostgreSQL
docker compose exec -T retrain python -m hotel_booking.replay `
  --api-url http://api:8000 `
  --processed-dir /app/data/processed `
  --stream-dir /tmp/stream `
  --months "2017-05,2017-06,2017-07" `
  --delay 0.05
```

- **Kết quả cần thấy:**
  - Terminal in 3 dòng JSON cho `2017-05` (6.305 dòng), `2017-06` (5.639 dòng), `2017-07` (5.310 dòng) đều có `labels_in_db` khớp số dòng.
  - **Tab 4 (Grafana):** hiện biểu đồ RPS, latency p50/p95/p99, phân bố xác suất và tỉ lệ drift tháng `2017-07` = **0,727** (16/22 cột).
  - **Tab 5 (Prometheus Alerts):** cảnh báo **`DataDrift`** chuyển sang trạng thái **`FIRING`** (`window="2017-07"`, `value=0.7273`).

### Bước D — Vòng tự động: `monitor_drift` → `retrain` → promote → `/reload` (~1–2 phút)

- Trong tối đa 2 phút (theo `MONITOR_DRIFT_SCHEDULE`), `monitor_drift` gọi `GET http://drift:8001/drift/latest`, thấy `drift_share = 0,7273 >= 0,5`, tự kích hoạt DAG `retrain` với `conf = {"reason": "drift", "window": "2017-07", "drift_share": "0.7273"}`.
- **Kết quả cần thấy:**
  - **Tab 3 (Airflow → DAG `retrain`):** run mới hiện `Conf: reason=drift, window=2017-07`, cả 4 task `run_retrain` → `was_promoted` → `reload_api` → `verify_api` đều xanh (`Success`).
  - **Tab 2 (MLflow → Models):** `Version 2` mới xuất hiện và giữ alias `@champion` (đã thắng v1 khi chấm chung trên tháng `2017-07`).
  - **Tab 4 (Grafana) / `GET /health`:** `Mô hình đang phục vụ` tự động đổi sang **`hotel-booking-cancellation/2`** mà **không cần restart container API**.

### Bước E — Minh họa cảnh báo hệ thống `ApiDown` (~1 phút, tùy chọn)

```powershell
docker compose stop api
# Chờ ~70 giây, refresh Tab 5 (Prometheus Alerts) để thấy cảnh báo ApiDown chuyển sang FIRING
docker compose start api
```

## 4. Số liệu thực tế đã kiểm chứng (Lần chạy 1 — 09/12/2026)

| Mốc | Kết quả đo thực tế | Ảnh minh chứng |
|---|---|---|
| Champion v1 (`logreg`) | Test ROC-AUC `0,8586`, PR-AUC `0,8243`, F1 `0,6821` | `reports/figures/swagger_api.png`, `streamlit_ui.png` |
| Replay holdout `05–07/2017` | 17.254 dòng log + nhãn ghi vào PostgreSQL; `2017-07` có 16/22 cột drift (`drift_share = 0,7273`) | `reports/figures/grafana_dashboard_api.png`, `grafana_dashboard_drift.png`, `prometheus_data_drift.png` |
| Vòng tự động `monitor_drift` → `retrain` | DAG `retrain` chạy hết 57s (4/4 task xanh), promote lên `champion` mới và `/reload` tự động sang `hotel-booking-cancellation/3` | `reports/figures/airflow_retrain_triggered.png`, `mlflow_runs.png`, `mlflow_registry.png` |
| Cảnh báo `ApiDown` | Bật `FIRING` sau 1 phút dừng `api` | `reports/figures/prometheus_api_down.png` |
