# Dự đoán khả năng quay lại cửa hàng mẹ và bé

Hướng dẫn sử dụng notebook [Cua_hang_me_va_be_du_doan_kha_nang_quay_lai.ipynb](Cua_hang_me_va_be_du_doan_kha_nang_quay_lai.ipynb) để tiền xử lý dữ liệu khảo sát, huấn luyện, so sánh mô hình và phân tích đặc trưng bằng SHAP.

Nhãn dự đoán được xây dựng từ câu trả lời về **ý định quay lại** của khách hàng:

- `1`: Có, chắc chắn hoặc nhiều khả năng sẽ quay lại.
- `0`: Không, chưa có kế hoạch hoặc sẽ chuyển sang nơi khác.

## 1. Dữ liệu

**Dữ liệu không được cung cấp trong repository. Để nhận dữ liệu phục vụ huấn luyện, vui lòng liên hệ email: [vandiep6c@gmail.com](mailto:vandiep6c@gmail.com).**

Notebook đọc **sheet đầu tiên** của file Excel. Hãy sử dụng file dữ liệu đúng mẫu được cung cấp, giữ nguyên tên và thứ tự các cột, không thêm cột số thứ tự.

File đầu vào cần có đúng **23 cột**, theo thứ tự:

```text
timestamp, gender, age, baby_age, location, membership, tenure,
frequency, recency, quantity, avg_order_value, purchase_trend,
purchase_channel, product_category, repeat_ratio, discount_ratio,
return_count, complaint_count, satisfaction, hesitation,
loyalty_reason, hesitation_reason, return_intention
```

Đây là tên nội bộ mà notebook gán sau khi đọc dữ liệu. Tiêu đề gốc của cột thứ 21, 22 và 23 phải lần lượt chứa `20c.`, `20b.` và `21.` để vượt qua bước kiểm tra cấu trúc. Các giá trị trả lời cần khớp danh mục được định nghĩa trong phần mã hóa đặc trưng.

## 2. Chạy trên Google Colab

Notebook hiện sử dụng `google.colab.files.upload()` để tải dữ liệu lên, nên có thể chạy trực tiếp trên Google Colab.

1. Mở [Google Colab](https://colab.research.google.com/) và tải file notebook `.ipynb` trong repository lên.
2. Chọn môi trường Python 3. Có thể dùng CPU; mã huấn luyện hiện tại không cấu hình GPU.
3. Thêm một ô mã ở đầu notebook và chạy lệnh cài thư viện:

   ```python
   %pip install numpy pandas matplotlib scikit-learn xgboost lightgbm shap openpyxl joblib
   ```

4. Nếu Colab yêu cầu khởi động lại phiên sau khi cài đặt, khởi động lại trước khi chạy tiếp.
5. Chạy lần lượt các ô từ **Cell 1 đến Cell 13** theo chú thích trong notebook. Khi Cell 1 mở hộp chọn file, tải lên **một file Excel dữ liệu gốc**.
6. Chờ huấn luyện, đánh giá và phân tích SHAP hoàn tất. Cell 13 sẽ thông báo `Hoàn thành huấn luyện!` và lưu mô hình.

GridSearchCV kết hợp kiểm định chéo nhiều vòng và phân tích SHAP có thể mất nhiều thời gian. Thời gian thực tế phụ thuộc số mẫu và tài nguyên phiên chạy. Các ô phụ thuộc kết quả của nhau nên cần chạy đúng thứ tự.

## 3. Quy trình huấn luyện

| Các ô | Nội dung |
| --- | --- |
| Cell 1–2 | Đọc Excel, kiểm tra cấu trúc, chuẩn hóa Unicode, khoảng trắng và mã hóa nhãn. |
| Cell 3–5 | Mã hóa one-hot, ordinal, multi-hot; tạo 55 đặc trưng và lưu dữ liệu đã mã hóa. |
| Cell 6 | Chia 80% dữ liệu huấn luyện và 20% kiểm thử, giữ tỷ lệ nhãn bằng `stratify=y`, dùng `random_state=42`. |
| Cell 7–9 | Nested Cross Validation trên tập huấn luyện: vòng ngoài 5 fold, vòng trong 3 fold để tối ưu siêu tham số bằng GridSearchCV. |
| Cell 10 | So sánh mô hình, đánh giá chênh lệch điểm train/validation và chọn mô hình tốt nhất. |
| Cell 11 | Tối ưu lại trên tập train, chọn ngưỡng phân lớp từ dự đoán out-of-fold của inner CV và đánh giá trên tập test. |
| Cell 12 | Phân tích SHAP trên tập train, xuất bảng và biểu đồ giải thích đặc trưng. |
| Cell 13 | Lưu mô hình, thứ tự đặc trưng, siêu tham số và thông tin huấn luyện. |

Các mô hình được so sánh gồm Logistic Regression, Decision Tree, Support Vector Machine, XGBoost, LightGBM và Gradient Boosting. Dummy Classifier với chiến lược `most_frequent` được dùng làm mô hình cơ sở (baseline).

Logistic Regression và SVM dùng `StandardScaler` trong pipeline. Siêu tham số được tối ưu theo **Accuracy**. Bảng xếp hạng ưu tiên Validation Accuracy, sau đó F1-macro, ROC-AUC và độ lệch chuẩn F1-macro; Dummy Classifier không tham gia lựa chọn mô hình cuối cùng.

Các chỉ số báo cáo gồm Accuracy, Precision, Recall, F1-score, F1-macro, ROC-AUC, Balanced Accuracy, Recall và F1 cho lớp `0`. Mục tiêu Accuracy ≥ 75% trong notebook là tiêu chí kiểm tra, không bảo đảm mọi dữ liệu đều đạt.

Lưu ý khi đọc báo cáo: một số trường hiện có tên `Best Inner F1-macro`, `Best CV F1-macro` hoặc `final_cv_f1_macro`, nhưng lấy giá trị từ `best_score_` của GridSearchCV. Với cấu hình `selection_metric = 'accuracy'`, các trường này thực tế chứa **Accuracy của inner CV**.

## 4. Các file kết quả

File được lưu trong thư mục làm việc của phiên chạy notebook.

| Nhóm | File và ý nghĩa |
| --- | --- |
| Dữ liệu sau tiền xử lý | `data_encoded.xlsx`, `data_encoded.csv`: 55 đặc trưng và nhãn `target`; `X.npy`, `y.npy`: ma trận đặc trưng và vector nhãn. |
| Kiểm định chéo | `nested_cv_results.xlsx`, `cross_validation_details.xlsx`, `best_parameters.xlsx`: kết quả tổng hợp, từng fold và siêu tham số. |
| So sánh mô hình | `model_comparison.xlsx`, `model_ranking.xlsx`, `overfit_evaluation.xlsx`: so sánh, xếp hạng và đánh giá overfit. |
| Kiểm thử | `test_results.xlsx`, `final_best_parameters.xlsx`, `predictions.xlsx`: điểm test, siêu tham số cuối cùng và dự đoán từng mẫu test. |
| Giải thích SHAP | `shap_feature_scores.xlsx`, `shap_values.xlsx` và các biểu đồ `shap_*.png`. |
| Mô hình | `best_model.pkl`, `feature_names.pkl`, `best_params.pkl`, `best_model_info.json`. |
| Biểu đồ đánh giá | Các file `.png`, gồm `confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png` và các biểu đồ so sánh. |

`best_model_info.json` chứa tên mô hình, cấu hình huấn luyện, các chỉ số đánh giá, danh sách đặc trưng, ý nghĩa nhãn và `decision_threshold` đã chọn.

Do notebook dùng backend Matplotlib `Agg`, biểu đồ được lưu thành file PNG. Mở các file trong bảng **Files** của Colab để xem và tải về. Hãy tải kết quả cần giữ trước khi kết thúc phiên vì file trong phiên Colab có thể bị mất khi phiên bị xóa hoặc đặt lại.

## 5. Sử dụng mô hình đã lưu

Đầu vào dự đoán phải được tiền xử lý giống Cell 2–4 và có đủ **55 đặc trưng theo đúng thứ tự** trong `feature_names.pkl`. `best_model.pkl` không bao gồm toàn bộ bước chuyển đổi câu trả lời khảo sát thô thành đặc trưng.

Ví dụ kiểm tra cách nạp mô hình bằng dữ liệu đã mã hóa sau khi chạy notebook:

```python
import json
import joblib
import pandas as pd

model = joblib.load('best_model.pkl')
feature_names = joblib.load('feature_names.pkl')
with open('best_model_info.json', encoding='utf-8') as f:
    model_info = json.load(f)

# Minh họa với 5 dòng đã mã hóa; đây không phải đánh giá trên dữ liệu mới.
encoded_data = pd.read_csv('data_encoded.csv')
X_input = encoded_data.loc[:, feature_names].head(5)
probability = model.predict_proba(X_input)[:, 1]
prediction = (probability >= model_info['decision_threshold']).astype(int)

print(pd.DataFrame({
    'Xac_suat_quay_lai': probability,
    'Nhan_du_doan': prediction,
}))
```

Sử dụng ngưỡng trong JSON để áp dụng cùng quy tắc phân lớp như bước đánh giá cuối cùng của notebook.

## 6. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
| --- | --- |
| `ModuleNotFoundError` | Chạy ô cài thư viện và khởi động lại phiên nếu được yêu cầu. |
| `Sai số lượng cột!` hoặc `Sai vị trí câu ...` | Kiểm tra sheet đầu tiên, đúng 23 cột và thứ tự câu hỏi của file dữ liệu gốc. |
| `Nhãn không hợp lệ` hoặc `Dữ liệu không hợp lệ tại ...` | Đối chiếu giá trị trả lời với các danh mục trong Cell 2–3; kiểm tra ô thiếu và nội dung bị sửa. |
| Lỗi chia tập hoặc số mẫu mỗi lớp không đủ cho CV | Kiểm tra phân bố nhãn, bổ sung dữ liệu hoặc điều chỉnh số fold phù hợp tại Cell 7. |
| Huấn luyện chậm hoặc hết RAM | Thu hẹp `param_grids` tại Cell 8 hoặc giảm `n_jobs` của GridSearchCV; giảm số mẫu `X_explain` tại Cell 12 nếu cần. |
| `NameError` sau khi chạy một ô giữa notebook | Chạy lại các ô trước đó theo thứ tự trong cùng phiên. |

Nếu chạy bằng Jupyter trên máy cá nhân, cài cùng các thư viện trên và thay phần `files.upload()` ở Cell 1 bằng đường dẫn file, ví dụ `df_raw = pd.read_excel('du_lieu.xlsx', sheet_name=0)`. Bỏ dòng import `google.colab` và các dòng dùng biến `uploaded` khi chuyển sang cách đọc này.
