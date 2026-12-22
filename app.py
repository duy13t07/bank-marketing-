"""Ứng dụng demo: dự đoán khách hàng có đăng ký tiền gửi kỳ hạn hay không (Bank Marketing).

Chạy:  streamlit run app.py
Cần thư mục models/ (sinh ra khi chạy xong notebook bank_marketing_ml.ipynb).
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = Path("models")


def add_features(d):
    """Giống hệt hàm trong notebook: pdays=999 nghĩa là chưa từng được liên hệ."""
    d = d.copy()
    d["pdays_contacted"] = (d["pdays"] != 999).astype(int)
    d["pdays"] = d["pdays"].replace(999, 0)
    return d


@st.cache_resource
def load_all():
    meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    models = {n: joblib.load(MODEL_DIR / f"{n}.joblib") for n in meta["models"]}
    return meta, models


def predict_all(row, meta, models):
    """row: dict {tên đặc trưng: giá trị}. Trả về {mô hình: (xác suất, quyết định)}."""
    x = add_features(pd.DataFrame([row]))
    out = {}
    for name, model in models.items():
        p = float(model.predict_proba(x)[:, 1][0])
        out[name] = (p, p >= meta["thresholds"][name])
    return out


def main():
    st.set_page_config(page_title="Dự đoán đăng ký tiền gửi", layout="wide")
    st.title("Dự đoán khách hàng đăng ký tiền gửi kỳ hạn")
    st.caption("Dữ liệu: UCI Bank Marketing. Mô hình KHÔNG dùng `duration` (độ dài cuộc gọi) vì chỉ biết sau cuộc gọi.")

    if not (MODEL_DIR / "meta.json").exists():
        st.error("Chưa có thư mục models/. Hãy chạy notebook bank_marketing_ml.ipynb trước.")
        return
    meta, models = load_all()

    tab_pred, tab_res = st.tabs(["Dự đoán", "Kết quả thực nghiệm"])

    with st.sidebar:
        st.header("Thông tin khách hàng và chiến dịch")
        row = {}
        for c in meta["input_features"]:
            if c in meta["cat_options"]:
                opts = meta["cat_options"][c]
                row[c] = st.selectbox(c, opts, index=0)
            else:
                s = meta["num_stats"][c]
                if s["is_int"]:
                    row[c] = st.number_input(c, min_value=int(s["min"]), max_value=int(s["max"]), value=int(s["median"]), step=1)
                else:
                    row[c] = st.number_input(c, min_value=float(s["min"]), max_value=float(s["max"]), value=float(s["median"]))
        st.caption("pdays = 999 nghĩa là khách chưa từng được liên hệ trước đó.")
        go = st.button("Dự đoán", type="primary")

    with tab_pred:
        if go:
            res = predict_all(row, meta, models)
            cols = st.columns(len(res))
            for col, (name, (p, yes)) in zip(cols, res.items()):
                with col:
                    st.subheader(name + (" ⭐" if name == meta["best_model"] else ""))
                    st.metric("Xác suất đăng ký", f"{p:.1%}")
                    st.write(f"Ngưỡng quyết định: **{meta['thresholds'][name]:.2f}**")
                    (st.success if yes else st.info)("Nên gọi: có khả năng đăng ký" if yes else "Khả năng đăng ký thấp")
            st.bar_chart(pd.Series({n: v[0] for n, v in res.items()}, name="Xác suất"))
            st.caption("⭐ là mô hình được chọn theo CV PR-AUC. Kết quả chỉ mang tính tham khảo.")
        else:
            st.write("Nhập thông tin ở thanh bên rồi bấm **Dự đoán**.")

    with tab_res:
        st.write("Kết quả trên tập test (đánh giá một lần):")
        st.dataframe(pd.DataFrame(meta["test_metrics"]).T)
        fig_dir = Path("figures")
        for f in ["test_curves_confusion.png", "permutation_importance.png"]:
            if (fig_dir / f).exists():
                st.image(str(fig_dir / f))


if __name__ == "__main__":
    main()
