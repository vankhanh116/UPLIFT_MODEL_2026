# UPLIFT MODEL 2026 — DAZONE 2026 · Vòng 3 Business Case

**Đội:** Ao Lai Ơi  
**Cuộc thi:** DAZONE 2026 — Vòng 3 (Business Case) & Đêm Chung kết

Dự án xây dựng **mô hình Uplift (Causal ML)** để ước lượng tác động của việc chào bán **sản phẩm Cash loan (T = cash)** so với **Credit Card (T = card)** lên khả năng khách hàng ký hợp đồng, từ đó đề xuất **chính sách phân bổ treatment cá nhân hóa** cho từng khách hàng (telesale nên chào Cash hay Card).

---

## 1. Bài toán

| Vòng | Mục tiêu | Đầu ra |
|---|---|---|
| **3.1** | Dự đoán xác suất ký `cash_sign`, `card_sign` dưới từng treatment và ước lượng uplift cho mỗi khách hàng | `customer_id, P(cash_sign=1_T=cash), P(cash_sign=1_T=card), P(card_sign=1_T=cash), P(card_sign=1_T=card), uplift_cash, uplift_card` |
| **3.2** | Từ kết quả 3.1, thiết kế chính sách gán treatment tối ưu (Cash hay Card) cho từng khách | `customer_id, f_treatment_cash, f_treatment_card` |

Đặc điểm dữ liệu: treatment được gán ngẫu nhiên, target mất cân bằng mạnh (tỉ lệ cash ≈ 1:16, card ≈ 1:36), ATE nhỏ (cash ≈ +0.76 điểm %, card ≈ +0.24 điểm %).

---

## 2. Phương pháp

### Vòng 3.1 — Uplift Modeling
1. **EDA & kiểm định giả thuyết** (10 kiểm định): ATE & phân bổ treatment, tính ngẫu nhiên của treatment assignment, pattern missing value, skewness/outliers, zero-inflation, Information Value (IV), ordinal encoding, uplift drivers, age binning (ANOVA), RobustScaler vs StandardScaler.
2. **Tiền xử lý & Feature Engineering**: chia train/val 80/20 (stratified theo treatment), xử lý missing, chia 4 nhóm tuổi, ordinal mapping, cờ zero-inflation, feature tổng quát và feature hướng uplift (`utilization_ratio`, `tls_fail_rate`, `Comfort_Index`, `Cash_Dominance`, `Search_Velocity`, …).
3. **Mô hình DR-X Hybrid (LightGBM) + IPW Weighting**
   - Propensity score `e(x)`
   - Outcome models chéo nhóm (`m0`, `m1` cho cash & card)
   - Counterfactual residuals → τ-learners (`tau0`, `tau1`)
   - Blend kiểu X-Learner: `uplift = e(x)·τ0 + (1 − e(x))·τ1`
4. **Tuning bằng Optuna**, retrain trên train+val, đánh giá bằng **Qini**.
5. **Giải thích mô hình bằng SHAP** (beeswarm, dependence plots, importance).

**Kết quả trên validation (Qini):**

| | Default params | Sau Optuna |
|---|---|---|
| Qini Cash | 0.00624 | **0.00679** |
| Qini Card | 0.00306 | **0.00368** |
| Qini Total | 0.00930 | **0.01048** |

Các driver uplift nổi bật: `cnt_month_from_last_appl`, `cnt_month_status1`, `cnt_lender_has2pay_last_24m`, `cnt_total_payment`, `cli_emp_period`, `avg_sign_vol`.

### Vòng 3.2 — Treatment Assignment Policy
- Tính lại score từ model Vòng 3.1, đặt baseline (Strategy Conversion Ratio trên dữ liệu random gốc).
- Hàm chấm chính sách **off-policy exact-matching** (có unit test), điểm **GeoMean**.
- So sánh nhiều decision rule ứng viên, backtest trên validation; kiểm tra độ vững bằng **Bootstrap CI**, **K-Fold stability**, sub-arm size, base-rate test.
- Rule được chọn: **`abs_conversion_argmax`** (so sánh `mu1_cash` vs `mu0_card`) kết hợp **phân khúc khách hàng rule-based** theo uplift; tối ưu cutoff số khách cần telesale.

---

## 3. Cấu trúc thư mục

```
.
├── [DAZONE 2026] THỂ LỆ VÒNG 3_ BUSINESS CASE.pdf
├── Note v3.docx                                   # Ghi chú làm bài
├── [DAZONE 2026]_Ao Lai Ơ_VÒNG 3.1_ BUSINESS CASE/
│   ├── ĐỀ THI CHÍNH THỨC VÒNG 3.1.pdf
│   ├── [SLIDE] VÒNG 3 BUSINESS CASE.pdf
│   ├── [Submission] VÒNG 3 BUSINESS CASE.csv
│   ├── [Code] VÒNG 3_ BUSINESS CASE/
│   │   ├── [Data Preprocessing] ....ipynb          # EDA, kiểm định, tiền xử lý, FE
│   │   ├── [EDA] ....ipynb                         # EDA trực quan, uplift theo phân khúc
│   │   └── [Uplift Model] ....ipynb                # DR-X Hybrid + Optuna + SHAP
│   └── [Additional Output] VÒNG 3 BUSINESS CASE/
│       ├── data/      # X/T/y train-val-test, feature_config.json
│       ├── eda/       # eda_artifacts.json
│       ├── models/    # propensity, m0/m1, tau/tau0/tau1 (.pkl), encoder, scaler
│       └── output/    # submission, model_results.json, Qini & SHAP plots
├── [DAZONE 2026]_[Ao Lai Ơ]_VÒNG 3.2_ BUSINESS CASE/
│   ├── ĐỀ THI CHÍNH THỨC VÒNG 3.2.pdf
│   ├── [SLIDE] VÒNG 3.2 BUSINESS CASE.pdf
│   ├── [Submission] VÒNG 3.2 BUSINESS CASE.csv
│   └── [CODE] VÒNG 3.2_ BUSINESS CASE/
│       ├── Data_Preprocessing.ipynb
│       ├── Uplift_Models.ipynb
│       ├── Treatment.ipynb                         # Thiết kế & backtest decision rules
│       └── abs_conversion_argmax_rulebased.ipynb   # Rule cuối + phân khúc khách hàng
└── [DAZONE 2026]_[Ao Lai ƠI]_SLIDE ĐÊM CHUNG KẾT/
    ├── Barem chi tiết vòng chung kết.pdf
    ├── THỂ LỆ PHẦN THI ĐẤU TRỰC TIẾP.pdf
    └── SLIDE ĐÊM CHUNG KẾT (.pdf, .pptx)
```

---

## 4. Cách chạy

**Thư viện chính:** `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `optuna`, `shap`, `scipy`, `matplotlib`, `seaborn`

```bash
pip install pandas numpy scikit-learn lightgbm optuna shap scipy matplotlib seaborn jupyter
```

Thứ tự chạy notebook:
1. **Vòng 3.1:** `Data Preprocessing` → `EDA` → `Uplift Model`
2. **Vòng 3.2:** `Data_Preprocessing` → `Uplift_Models` → `Treatment` → `abs_conversion_argmax_rulebased`

> Lưu ý: dữ liệu gốc của BTC (`dazone_sample`) không kèm trong repo; cần đặt file dữ liệu vào đúng đường dẫn khai báo trong notebook trước khi chạy.
