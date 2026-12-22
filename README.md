# Dự đoán khách hàng đăng ký tiền gửi kỳ hạn (UCI Bank Marketing)

Đề tài cuối kỳ môn Chuyên đề cơ sở (Machine Learning). Bài toán phân lớp nhị phân trên dữ liệu mất cân bằng; so sánh Logistic Regression (baseline), Random Forest và Gradient Boosting (XGBoost).

## Cấu trúc
```
bank_marketing_ml.ipynb   Notebook chính: EDA → tiền xử lý → baseline → thí nghiệm → tuning → test → lưu mô hình
temporal_split.py         Thí nghiệm chia theo thời gian (Phụ lục E của báo cáo)
app.py                    Ứng dụng demo Streamlit (đọc thư mục models/)
requirements.txt          Thư viện cần cài
models/                   (sinh ra khi chạy notebook) *.joblib + meta.json
figures/, tables/         (sinh ra khi chạy notebook) hình và bảng dùng cho báo cáo
```

## Dữ liệu
UCI Machine Learning Repository, *Bank Marketing* (ID 222): https://archive.ics.uci.edu/dataset/222/bank+marketing
Dùng file `bank-additional-full.csv` (dấu `;`). Notebook tự tải; nếu không tải được, tải thủ công và đặt file cạnh notebook.
Trích dẫn: Moro, S., Rita, P., Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository.

## Chạy trên Google Colab / Kaggle (khuyến nghị)
1. Tải `bank_marketing_ml.ipynb` lên Colab (hoặc Kaggle).
2. Ô đầu tiên: `!pip install -q xgboost imbalanced-learn shap` (Colab thường đã có sẵn xgboost và imbalanced-learn).
3. Chạy tuần tự từng ô (Runtime → Run all). Thời gian: khoảng vài phút đến vài chục phút tuỳ mục tuning (`N_ITER = 20`).
4. Kết quả được ghi vào `figures/`, `tables/`, `models/`.

## Chạy cục bộ
```
python -m venv .venv && .venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook bank_marketing_ml.ipynb              # chạy hết các ô
streamlit run app.py                                  # mở demo tại http://localhost:8501
python temporal_split.py                              # thí nghiệm Phụ lục E, ghi tables/temporal_split.csv
```

Nếu `app.py` báo lỗi khi đọc `models/*.joblib` (khác phiên bản thư viện), hãy chạy lại notebook để sinh lại mô hình.

## Tái lập kết quả
Mọi bước ngẫu nhiên dùng `SEED = 42`. Chia dữ liệu 80/20 phân tầng; test chỉ dùng một lần ở mục 10 của notebook.
Chế độ chạy nhanh để kiểm tra lỗi: đặt biến môi trường `QUICK=1` (giảm số fold, số cây, số lần tuning).

## Các điểm thiết kế chính
- Loại cột `duration` khỏi mô hình chính (chỉ biết sau cuộc gọi, gây data leakage); có thí nghiệm đo mức "tốt giả tạo" khi dùng nó.
- Xoá dòng trùng trước khi chia; mọi tiền xử lý nằm trong `Pipeline` nên không rò rỉ giữa các fold.
- Tiêu chí chọn mô hình: PR-AUC trong cross-validation; ngưỡng quyết định chọn trên dự đoán out-of-fold của tập train.
- SMOTE chỉ áp dụng trong fold huấn luyện (`imblearn.Pipeline`).

## Đóng góp thành viên

| Họ tên | MSHV | Công việc | Tỷ lệ |
|---|---|---|---|
| Võ Tấn Duy | 266A010009 | Toàn bộ đề tài | 100% |
