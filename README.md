# Credit Risk Research

**Dự báo rủi ro tín dụng bằng Machine Learning kết hợp hiệu chỉnh xác suất và đánh giá nhạy cảm với chi phí**  
*Credit Risk Prediction with Machine Learning, Probability Calibration and Cost-Sensitive Evaluation*

Dự án nghiên cứu khoa học của nhóm sinh viên Đại học Bách khoa Hà Nội. Nghiên cứu so sánh khả năng phân biệt, chất lượng xác suất và chi phí quyết định của Logistic Regression, Random Forest và XGBoost trên bộ dữ liệu Default of Credit Card Clients.

> Phạm vi: dự báo không thanh toán đúng hạn trong kỳ thanh toán tiếp theo của khách hàng thẻ tín dụng. Các kịch bản chi phí là giả định nghiên cứu, không phải số tiền tổn thất thực tế hay một hệ thống chấm điểm tín dụng sẵn sàng triển khai.

## 1. Mục tiêu nghiên cứu

- So sánh ROC-AUC, F1 và Brier Score của ba mô hình trước và sau hiệu chỉnh xác suất (Sigmoid và Isotonic).
- Đánh giá tác động của điều chỉnh ngưỡng phân loại dựa trên Cost Matrix so với ngưỡng mặc định 0.5.
- Khảo sát mối quan hệ giữa chất lượng xác suất và chi phí quyết định: Brier Score tốt hơn có nhất thiết dẫn tới chi phí thấp hơn không?
- Xây dựng quy trình có thể tái lập, tách biệt dữ liệu huấn luyện, hiệu chỉnh và kiểm tra cuối cùng.

**Nhóm nghiên cứu:** Trần Duy Hưng, Đức Phương và Phương Linh.

## 2. Dữ liệu

- Nguồn: [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), ID 350.
- 30.000 mẫu; 23 đặc trưng đầu vào; một biến mục tiêu `default`.
- `default = 1`: khách hàng có default trong kỳ tiếp theo; `default = 0`: không default.
- 6.636 mẫu default (22,12%) và 23.364 mẫu non-default (77,88%).
- Đặc trưng gồm hạn mức tín dụng, thông tin nhân khẩu học, trạng thái thanh toán, dư nợ hóa đơn và số tiền đã thanh toán trong sáu tháng.

`load_data()` tải dữ liệu qua `ucimlrepo` khi chưa có bản CSV cục bộ, chuẩn hóa tên cột, kiểm tra kích thước, nhãn, chỉ số và giá trị thiếu, rồi lưu vào `data/raw/taiwan_credit.csv`. Các lần gọi sau ưu tiên bản CSV cục bộ. Dữ liệu gốc và các mô hình serialized được loại khỏi Git theo `.gitignore`.

## 3. Thiết kế thực nghiệm

| Tập dữ liệu | Tỷ lệ | Số mẫu | Mục đích |
|---|---:|---:|---|
| Training | 60% | 18.000 | EDA, tiền xử lý, huấn luyện và tuning |
| Calibration | 20% | 6.000 | Fit bộ hiệu chỉnh xác suất; khảo sát chi phí nội mẫu |
| Test | 20% | 6.000 | Đánh giá cuối cùng theo thiết kế đã cố định |

Phân chia hai lần bằng `train_test_split(..., stratify=y, random_state=42)`, giữ tỷ lệ lớp gần tương đương và kiểm tra các tập không trùng chỉ số.

```mermaid
flowchart TD
    D[UCI dataset] --> S[Stratified split 60/20/20]
    S --> T[Training set]
    S --> C[Calibration set]
    S --> E[Test set]
    T --> ED[EDA]
    T --> M[Pipeline + 5-fold CV + tuning]
    M --> U[Refit models on Training]
    U --> K[Freeze base models + fit calibrators]
    C --> K
    K --> V[9 variants: raw / sigmoid / isotonic]
    V --> R[Final evaluation with fixed policies]
    E --> R
    R --> F[CSV results]
    F --> P[Notebooks and generate_figures.py]
```

### 3.1. Tiền xử lý và mô hình

`ColumnTransformer` xử lý 14 biến số và 9 biến phân loại. Logistic Regression sử dụng StandardScaler cho biến số; Random Forest và XGBoost giữ nguyên các biến số. Cả ba dùng OneHotEncoder (`handle_unknown="ignore"`, `sparse_output=False`) cho biến phân loại. Bộ tiền xử lý nằm trong Pipeline với hai bước `preprocessor` và `model`, được fit trong quá trình huấn luyện từng fold để tránh rò rỉ thông tin giữa fold.

### 3.2. Hyperparameter Tuning

Sử dụng Stratified 5-fold Cross Validation với ROC-AUC làm tiêu chí tối ưu; `random_state=42`.

| Mô hình | Phương pháp | Số cấu hình |
|---|---|---:|
| Logistic Regression | GridSearchCV | 7 |
| Random Forest | RandomizedSearchCV | 25 |
| XGBoost | RandomizedSearchCV | 30 |

Tuning chỉ sử dụng tập Training. Các tham số tốt nhất được lưu dưới dạng JSON với tiền tố `model__`. Mô hình cuối cùng được huấn luyện lại trên toàn bộ Training Set bằng các tham số đã lưu.

### 3.3. Probability Calibration

Ba trạng thái của mỗi mô hình: `uncalibrated`, `sigmoid`, `isotonic`. `FrozenEstimator` giữ mô hình gốc đã fit; `CalibratedClassifierCV` học ánh xạ hiệu chỉnh trên Calibration Set. Tổng cộng có 9 phiên bản đánh giá.

### 3.4. Evaluation và Cost Matrix

- ROC-AUC: khả năng phân biệt hai lớp; cao hơn tốt hơn.
- F1: trung bình điều hòa của Precision và Recall, tính tại ngưỡng 0.5; cao hơn tốt hơn.
- Brier Score: trung bình bình phương sai số xác suất; thấp hơn tốt hơn.
- Reliability Diagram và ECE (10 bin đều): phân tích bổ sung chất lượng hiệu chỉnh.
- Average Precision (AP): chỉ số bổ sung trên đường Precision-Recall.

Chi phí của TP và TN được giả định bằng 0. Tổng chi phí: `TC = C_FP * FP + C_FN * FN`. Chi phí trung bình: `TC / N`. Với xác suất đúng và chi phí sai lầm cố định, ngưỡng tối ưu về chi phí kỳ vọng là `C_FP / (C_FP + C_FN)`.

| C_FP | C_FN | Ngưỡng mặc định | Ngưỡng theo chi phí |
|---:|---:|---:|---:|
| 1 | 1 | 0.5 | 0.5 |
| 1 | 5 | 0.5 | 1/6 ≈ 0.166667 |
| 1 | 10 | 0.5 | 1/11 ≈ 0.090909 |

Không chọn lại ngưỡng, mô hình hay hyperparameter dựa trên Test Set. Đường cong chi phí theo ngưỡng trên Calibration Set chỉ là khảo sát nội mẫu vì bộ hiệu chỉnh được fit trên cùng tập.

## 4. Cấu trúc repository

```text
credit-risk-research-/
├── configs/
├── data/
│   └── raw/taiwan_credit.csv          # Sinh khi tải dữ liệu; không commit
├── docs/
│   └── interface_contract.md          # Giao diện giữa các module
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_comparison.ipynb
│   ├── 03_calibration.ipynb
│   └── 04_cost_analysis.ipynb
├── src/
│   ├── data/
│   │   ├── load_data.py
│   │   ├── split.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── logistic.py
│   │   ├── random_forest.py
│   │   ├── xgboost_model.py
│   │   ├── tuning.py
│   │   └── tune_random_forest.py
│   ├── evaluation.py
│   ├── calibration.py
│   ├── cost_analysis.py
│   └── visualization.py
├── tests/
│   ├── conftest.py
│   ├── test_load_data.py
│   ├── test_split.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_random_forest.py
│   ├── test_calibration.py
│   ├── test_evaluation.py
│   ├── test_cost_analysis.py
│   ├── test_integration.py
│   └── test_visualization.py
├── results/
│   ├── tuning/                       # Best params và kết quả CV
│   ├── final/                        # 9 CSV thực nghiệm
│   └── figures/
│       ├── eda/
│       ├── models/
│       ├── calibration/
│       └── cost/
├── reports/
├── run_experiment.py
├── generate_figures.py
├── requirements.txt
├── .gitignore
└── README.md
```

Các thư mục đầu ra được tạo trong quá trình chạy; có thể chưa tồn tại sau khi clone. Cấu trúc trên mô tả phiên bản nghiên cứu sau khi tích hợp các file phân tích bổ sung.

| Thành phần | Trách nhiệm |
|---|---|
| `src/data/load_data.py` | Tải, chuẩn hóa và kiểm tra dữ liệu |
| `src/data/split.py` | Chia tập và kiểm tra giao nhau |
| `src/data/preprocessing.py` | Tạo ColumnTransformer và Pipeline |
| `src/models/` | Xây dựng, huấn luyện và tuning mô hình |
| `src/evaluation.py` | Tính chỉ số đánh giá |
| `src/calibration.py` | Hiệu chỉnh xác suất |
| `src/cost_analysis.py` | Tính ngưỡng, FP, FN và chi phí |
| `src/visualization.py` | Các hàm đọc kết quả và tạo Figure |
| `tests/` | Unit Test, Integration Test và kiểm thử trực quan hóa |
| `run_experiment.py` | Readiness Check và thực nghiệm cuối cùng |
| `generate_figures.py` | Tạo biểu đồ và bảng phân tích từ CSV |

## 5. Cài đặt môi trường

Yêu cầu Python 3.12 (nhóm sử dụng 3.12.10), Git, và kết nối Internet cho lần tải thư viện/dữ liệu đầu tiên. VS Code và phần mở rộng Python/Jupyter được khuyến nghị để sử dụng Notebook.

### Windows PowerShell

```powershell
git clone https://github.com/huzytrn0807/credit-risk-research-
cd credit-risk-research-
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python --version
python -m pip check
```

Nếu PowerShell chặn kích hoạt môi trường, có thể gọi trực tiếp `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Các lệnh `python` bên dưới khi đó thay bằng `.\.venv\Scripts\python.exe`.

Nếu đã clone, không cần clone lại: dùng `git status`, `git fetch origin` và cập nhật nhánh phù hợp sau khi lưu thay đổi đang làm. Nếu repository giới hạn quyền truy cập, cần được cấp quyền trước khi clone.

`requirements.txt` là danh sách phiên bản được nhóm ghim. Không tự nâng cấp thư viện nếu mục tiêu là tái lập kết quả cũ. `FrozenEstimator` trong module calibration yêu cầu phiên bản scikit-learn hỗ trợ API này. Có thể lưu môi trường thực tế và commit để đối chiếu (không chứa thông tin xác thực):

```powershell
python -m pip freeze > environment_freeze.txt
git rev-parse HEAD
```

## 6. Chạy nghiên cứu

Tất cả các lệnh dưới đây được chạy tại thư mục gốc repository, trong cùng môi trường Python.

### 6.1. Tải dữ liệu và kiểm tra phân chia

```powershell
python -m src.data.load_data
python -m src.data.split
```

Đầu ra mong đợi: 30.000 mẫu, 23 đặc trưng; các tập Training/Calibration/Test lần lượt 18.000/6.000/6.000 mẫu. Lần đầu cần Internet để lấy dữ liệu từ UCI; lần sau có thể dùng dữ liệu đã tải.

### 6.2. EDA (tùy chọn để tái tạo hình)

Mở `notebooks/01_eda.ipynb`, chọn Python kernel của `.venv`, nhấn **Run All**. Notebook phân tích Training Set và xuất 9 ảnh EDA trong `results/figures/eda/`, cùng các bảng thống kê dữ liệu trong `results/`.

### 6.3. Hyperparameter Tuning (chỉ chạy khi cần tái lập từ đầu)

Nếu các JSON tham số tốt nhất và CSV CV đã đầy đủ, có thể bỏ qua bước này và giữ nguyên kết quả tuning đã lưu.

```powershell
python -m src.models.tuning
python -m src.models.tune_random_forest
```

Lệnh thứ nhất tuning Logistic Regression và XGBoost; lệnh thứ hai tuning Random Forest. Các file kết quả nằm trong `results/tuning/`. Việc chạy lại sẽ ghi đè file kết quả tương ứng. `tuning_summary.csv` trong phiên bản hiện tại chứa LR và XGB; các chỉ số tuned của RF được module visualization lấy từ `random_forest_cv_results.csv`. Baseline RF được script in ra nhưng chưa lưu vào bảng tổng hợp; vì vậy khi chỉ có các CSV cũ, baseline RF phải được để trống.

### 6.4. Kiểm thử

```powershell
python -m pytest tests/ -v
python run_experiment.py
```

Bộ test dự kiến gồm **80 phép thử** (49 test ban đầu + 3 integration test + 28 visualization test). Integration Test và Visualization Test sử dụng dữ liệu giả lập và thư mục tạm, không ghi đè kết quả nghiên cứu thật. Các test mới kiểm tra số đếm ma trận nhầm lẫn, ngưỡng, xác suất và nhãn hợp lệ, tính nhất quán của mẫu, thang màu chung, việc xuất ảnh/CSV và đối chiếu F1 Score. Có thể kiểm tra riêng bằng `python -m pytest tests/test_visualization.py -v`. Nếu kiểm thử không đạt, xử lý lỗi trước khi chạy thực nghiệm. Số test thực tế cần xác nhận từ log của môi trường chạy.

`python run_experiment.py` chỉ kiểm tra các thành phần cần thiết và JSON tuning. Khi sẵn sàng, chương trình in `ALL REQUIRED COMPONENTS ARE READY`; thông báo này không có nghĩa là các mô hình đã được đánh giá trên Test.

### 6.5. Thực nghiệm cuối cùng

Chỉ chạy khi đã cố định thiết kế nghiên cứu. Nếu muốn tái tạo hình từ kết quả có sẵn, bỏ qua bước này.

```powershell
python run_experiment.py --final 2>&1 | Tee-Object -FilePath final_run.txt
```

Chương trình huấn luyện mô hình bằng hyperparameter đã lưu, hiệu chỉnh trên Calibration Set, đánh giá 9 phiên bản trên Test và xuất các bảng CSV. Lệnh có thể ghi đè các kết quả cũ trong `results/final/`; hãy lưu bản kết quả gốc trước khi tái lập. Không thay đổi thiết kế dựa trên các số liệu Test.

| File trong `results/final/` | Số dòng của lần chạy đã lưu | Nội dung |
|---|---:|---|
| `metrics.csv` | 9 | ROC-AUC, F1, Brier Score |
| `cost_results.csv` | 27 | Chi phí ở ngưỡng theo chi phí |
| `reliability_data.csv` | 86 | Các bin không rỗng; tối đa 90 |
| `logistic_regression_metrics.csv` | 3 | Kết quả riêng LR |
| `random_forest_metrics.csv` | 3 | Kết quả riêng RF |
| `xgboost_metrics.csv` | 3 | Kết quả riêng XGB |
| `test_predictions.csv` | 54.000 | Chỉ số dòng, nhãn, xác suất và nhãn dự báo |
| `cost_comparison.csv` | 54 | Đối chiếu hai chính sách ngưỡng |
| `calibration_threshold_results.csv` | 2.727 | Chi phí tại 101 ngưỡng trên Calibration Set |

### 6.6. Phân tích và tạo biểu đồ

Không huấn luyện lại mô hình. Cần có CSV trong `results/final/` và `results/tuning/` trước khi chạy toàn bộ nhóm biểu đồ.

```powershell
python generate_figures.py
```

Hoặc tạo từng nhóm:

```powershell
python generate_figures.py --group models
python generate_figures.py --group calibration
python generate_figures.py --group cost
python generate_figures.py --help
```

Tham số tùy chọn `--dpi` (mặc định 300), `--final-dir`, `--tuning-dir`, `--figure-dir` cho phép đổi độ phân giải, đường dẫn đầu vào/đầu ra. Các file trùng tên trong thư mục đầu ra sẽ được ghi đè.

| Nhóm | Thư mục | Số ảnh PNG | Bảng CSV bổ sung |
|---|---|---:|---:|
| EDA (chạy Notebook riêng) | `results/figures/eda/` | 9 | Các bảng EDA ở `results/` |
| Model Comparison | `results/figures/models/` | 12 | 1 |
| Calibration | `results/figures/calibration/` | 8 | 2 |
| Cost Analysis | `results/figures/cost/` | 24 | 3 |

Có thể đọc và chạy tương tác các Notebook `02_model_comparison.ipynb`, `03_calibration.ipynb`, `04_cost_analysis.ipynb` thay cho script tạo hình. Chúng dùng chung `src/visualization.py`. Script tạo **44 ảnh phân tích và 6 CSV**; không chạy EDA. Nếu có cả 9 ảnh EDA, tổng cộng có **53 ảnh chuẩn**.

#### Ma trận nhầm lẫn của chín biến thể

Tại ngưỡng cố định $t=0{,}5$, nhãn dự báo được tính lại từ `y_proba` bằng quy tắc $\hat{y}=1$ nếu $p\geq t$, không sử dụng trực tiếp cột `y_pred`. Hàng là nhãn thực, cột là nhãn dự báo; thứ tự lớp là 0 (Non-default), 1 (Default). Các hình dùng chung thang màu khi có đủ chín biến thể.

| File trong `results/figures/models/` | Nội dung |
|---|---|
| `confusion_matrices.png` | 3 ma trận của các mô hình chưa hiệu chỉnh (Uncalibrated) |
| `confusion_matrices_sigmoid.png` | 3 ma trận sau hiệu chỉnh Sigmoid |
| `confusion_matrices_isotonic.png` | 3 ma trận sau hiệu chỉnh Isotonic |
| `confusion_matrices_all_9.png` | 9 ma trận (hàng: phương pháp hiệu chỉnh; cột: mô hình) |
| `confusion_matrices_summary.csv` | 9 dòng, gồm model, calibration, TN, FP, FN, TP, precision, recall, f1 |

Notebook `02_model_comparison.ipynb` và `generate_figures.py --group models` cùng gọi các hàm `calculate_confusion_summary()`, `plot_confusion_matrices()` và `plot_all_confusion_matrices()` trong module `src/visualization.py`. Cả hai đối chiếu F1 với `metrics.csv` trước khi xuất bảng. Trong Notebook, `EXPORT_SINGLE_MATRICES = True` (mặc định) còn xuất 6 ảnh riêng của các biến thể Sigmoid và Isotonic với tên `confusion_matrix_<model>_<method>.png`, sử dụng `plot_single_confusion_matrix()`. Đặt biến thành `False` để không tạo các ảnh riêng trong lần chạy đó; các ảnh đã có không tự bị xóa. Sáu ảnh riêng không nằm trong 44 ảnh CLI, nên tổng số ảnh có thể là 59 nếu tính cả chúng và 9 ảnh EDA.

Các phân tích này chỉ đọc dự báo Test đã lưu, không huấn luyện lại mô hình, không hiệu chỉnh lại xác suất và không dùng Test để chọn ngưỡng.

## 7. Kết quả thực nghiệm đã ghi nhận

Nguồn: các CSV trong gói `experiment_results.zip` của nhóm; các chỉ số dưới đây là kết quả quan sát được của lần chạy đã lưu, không phải cam kết rằng mọi môi trường sẽ tái tạo giống hoàn toàn.

### 7.1. Cross Validation

| Mô hình | Baseline AUC | Tuned AUC | CV SD | Train-fold AUC | Số cấu hình |
|---|---:|---:|---:|---:|---:|
| LR | 0.773442 | 0.773729 | 0.005707 | 0.777651 | 7 |
| RF | Chưa lưu | 0.781943 | 0.003098 | 0.918581 | 25 |
| XGB | 0.779392 | 0.785451 | 0.001967 | 0.826568 | 30 |

### 7.2. Test Set (6.000 mẫu)

| Model | Calibration | ROC-AUC | F1 (t=0.5) | Brier Score |
|---|---|---:|---:|---:|
| LR | Uncalibrated | 0.760136 | 0.461766 | 0.138526 |
| LR | Sigmoid | 0.760136 | 0.463811 | 0.138504 |
| LR | Isotonic | 0.758243 | **0.479577** | 0.139027 |
| RF | Uncalibrated | 0.774449 | 0.459259 | **0.135567** |
| RF | Sigmoid | 0.774449 | 0.463427 | 0.136265 |
| RF | Isotonic | 0.773201 | 0.478649 | 0.136193 |
| XGB | Uncalibrated | **0.779091** | 0.452322 | 0.135741 |
| XGB | Sigmoid | **0.779091** | 0.454545 | 0.136996 |
| XGB | Isotonic | 0.777875 | 0.464460 | 0.136068 |

### 7.3. Chi phí theo kịch bản

| C_FP:C_FN | Phiên bản có chi phí thấp nhất quan sát được | Tổng chi phí | Khoảng giảm chi phí so với t=0.5 (9 phiên bản) |
|---|---|---:|---:|
| 1:1 | LR + Isotonic | 1.083 | 0% |
| 1:5 | XGB + Sigmoid | 3.384 | 20,20% đến 25,98% |
| 1:10 | XGB + Isotonic | 4.153 | 48,71% đến 53,08% |

Các giá trị thấp nhất chỉ mang tính mô tả, không phải lựa chọn mô hình triển khai dựa trên Test. Đơn vị chi phí là giả định. Với kịch bản 1:5, XGB + Sigmoid làm Brier tăng từ 0.135741 lên 0.136996 nhưng chi phí giảm từ 3.412 xuống 3.384. Kết quả cho thấy chất lượng xác suất tổng thể và chi phí quyết định tại một ngưỡng không nhất thiết cải thiện đồng thời.

## 8. Khả năng tái lập, giới hạn và hướng phát triển

- Giữ nguyên bản dữ liệu, thứ tự dòng, phiên bản Python/thư viện, random seed, tham số tuning và commit dùng cho lần chạy gốc. Có thể có khác biệt số học giữa các hệ điều hành hoặc phiên bản thư viện.
- Không dùng Test Set để fit preprocessing, tuning, calibration hay chọn ngưỡng. Các phân tích ECE, AP và Brier–Cost bổ sung sau thực nghiệm là mô tả, không phải tiêu chí chọn mô hình mới.
- Chênh lệch quan sát được chưa được kiểm định ý nghĩa thống kê; nghiên cứu chưa xác thực trên dữ liệu độc lập ngoài UCI Taiwan.
- Chi phí đang cố định theo kịch bản, chưa mô hình hóa chi phí riêng từng khách hàng, EAD/LGD hay lợi nhuận cho vay thực tế.
- Hướng phát triển: paired bootstrap để ước lượng bất định; kiểm tra fairness, robustness, drift; đánh giá trên dữ liệu khác và triển khai example-dependent cost khi có dữ liệu phù hợp.
- Trước khi chia sẻ repository hoặc kết quả, kiểm tra dữ liệu, thông tin nhận dạng và bí mật không bị đưa vào Git. Không coi dự án là công cụ phê duyệt tín dụng thực tế.

## 9. Tài liệu tham khảo

1. Yeh, I.-C., & Lien, C.-H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*. Expert Systems with Applications, 36(2), 2473–2480.
2. Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting good probabilities with supervised learning*. Proceedings of the 22nd International Conference on Machine Learning.
3. Bahnsen, A. C., Aouada, D., & Ottersten, B. (2014). *Example-dependent cost-sensitive logistic regression for credit scoring*. International Conference on Machine Learning and Applications.
4. [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
5. [scikit-learn documentation](https://scikit-learn.org/stable/) và [XGBoost documentation](https://xgboost.readthedocs.io/).
