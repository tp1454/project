# Dự đoán nhiệt độ nóng chảy từ cấu trúc phân tử

Dự án nhóm sử dụng RDKit để trích xuất đặc trưng phân tử và LightGBM để dự đoán nhiệt độ nóng chảy. Các notebook ghi lại những thử nghiệm chọn đặc trưng, tối ưu bằng thuật toán di truyền và diễn giải mô hình.

## Đọc kết quả

- [Dữ liệu đầu vào](main-data/) có các bảng phân tử và nhiệt độ nóng chảy.
- [Notebook phân tích khám phá](work/newversion/Features_sorted/result/data/eda.ipynb) trình bày phân bố dữ liệu, đặc trưng phân tử, các trường hợp cực trị và biểu đồ SHAP. Phần tổng kết ở cuối notebook tóm tắt kết quả phân tích.
- [Kết quả chọn đặc trưng](work/newversion/results/eda-GA/) lưu các tệp JSON từ quá trình thử nghiệm.
- [Ứng dụng dự đoán](work/steamlit/predict_app.py) là điểm vào của bản demo Streamlit.

Có thể đọc notebook trực tiếp trên GitHub. Để chạy lại, kiểm tra các ô import, đường dẫn đầu vào và các tệp mô hình của phiên bản đang dùng trước khi thực thi. Thư mục [legacy](legacy/) lưu các phiên bản thử nghiệm trước đó.
