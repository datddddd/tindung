from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import warnings
import json 
warnings.filterwarnings('ignore') # Tắt cảnh báo

app = Flask(__name__)

# Cấu hình tên file mô hình và kết quả
MODEL_FILES = {
    "model_lr.pkl": "Logistic Regression",
    "model_dt.pkl": "Decision Tree",
    "model_rf.pkl": "Random Forest",
    "model_knn.pkl": "KNN"
}
SCALER_FILE = "scaler.pkl"
ENCODERS_FILE = "encoders.pkl"
MODEL_RESULTS_FILE = "model_results.json" 

# ===== 1️⃣ Load mô hình, scaler, và KẾT QUẢ ĐÁNH GIÁ =====
models = {}
scaler = None
encoders = None
model_results = {} 
is_ready = False

try:
    # Load Scaler và Encoders
    scaler = joblib.load(SCALER_FILE)
    encoders = joblib.load(ENCODERS_FILE)

    # Load tất cả các mô hình
    for file_name in MODEL_FILES.keys():
        models[file_name] = joblib.load(file_name)
        print(f"✅ Đã load mô hình: {MODEL_FILES[file_name]} ({file_name})")
    
    # 🎯 Load Kết quả đánh giá từ JSON
    with open(MODEL_RESULTS_FILE, 'r') as f:
        loaded_results = json.load(f)
        model_results = loaded_results
        print(f"✅ Đã load kết quả đánh giá từ: {MODEL_RESULTS_FILE}")
        
    is_ready = True
except FileNotFoundError as e:
    # Nếu thiếu file, hệ thống không sẵn sàng
    print(f"❌ Lỗi: Không tìm thấy file mô hình/scaler/encoder/results. Vui lòng chạy model_training.py. Lỗi: {e}")
except Exception as e:
    print(f"❌ Lỗi khi load mô hình hoặc file JSON: {e}")

# ===== 2️⃣ Các cột được dùng trong huấn luyện (ĐÃ BỔ SUNG OCCUPATION_TYPE VÀ DAYS_EMPLOYED_ANOM) =====
expected_features = [
    'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
    'CNT_CHILDREN', 'AMT_INCOME_TOTAL',
    'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
    'NAME_FAMILY_STATUS', 'CNT_FAM_MEMBERS',
    'DAYS_EMPLOYED', 'FLAG_MOBIL', 'FLAG_EMAIL',
    'OCCUPATION_TYPE', # 👈 Cột mới được thêm
    'DAYS_EMPLOYED_ANOM' # 👈 Cột được tạo ra từ DAYS_EMPLOYED
]

# ===== 3️⃣ Trang chính (Truyền model_results đã load) =====
@app.route('/')
def index():
    # Truyền cả is_system_ready và model_results vào template
    return render_template('index.html', model_results=model_results, is_system_ready=is_ready)


# ===== 4️⃣ API dự đoán (ĐÃ THÊM LOGIC XỬ LÝ FEATURE MỚI) =====
@app.route('/predict', methods=['POST'])
def predict():
    if not is_ready:
        return jsonify({'error': 'Hệ thống chưa sẵn sàng, thiếu các file mô hình.'}), 500
        
    try:
        data = request.json
        model_file_name = data.pop('model_name', None) 

        if model_file_name is None or model_file_name not in models:
            return jsonify({'error': 'Vui lòng chọn một mô hình hợp lệ.'}), 400

        # Chọn mô hình dựa trên tên file được chọn
        model = models[model_file_name]
        
        # Xây dựng DataFrame từ input
        df = pd.DataFrame([data])

        # =================================================================
        # 🎯 BƯỚC SỬA 1: Xử lý giá trị thiếu cho OCCUPATION_TYPE
        # =================================================================
        # Nếu người dùng không nhập OCCUPATION_TYPE (dữ liệu thiếu)
        if 'OCCUPATION_TYPE' not in df.columns or df['OCCUPATION_TYPE'].isnull().any():
            df['OCCUPATION_TYPE'] = 'Unknown' 
        
        # =================================================================
        # 🎯 BƯỚC SỬA 2: Xử lý DAYS_EMPLOYED_ANOM (Tạo Feature mới)
        # =================================================================
        # Giá trị bất thường là 365243 (Không làm việc)
        if 'DAYS_EMPLOYED' in df.columns:
            # Tạo cột DAYS_EMPLOYED_ANOM: 1 nếu là giá trị bất thường, 0 nếu không
            df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)
            # Thay thế giá trị bất thường bằng 0 để chuẩn hóa
            df['DAYS_EMPLOYED'].replace(365243, 0, inplace=True)
        else:
            # Nếu cột DAYS_EMPLOYED không tồn tại, tạo cả hai cột với giá trị mặc định
            df['DAYS_EMPLOYED'] = 0
            df['DAYS_EMPLOYED_ANOM'] = 0
            
        # Mã hóa các cột phân loại bằng encoder đã huấn luyện
        for col, enc in encoders.items():
            if col in df.columns:
                try:
                    df[col] = enc.transform(df[col])
                except:
                    # Nếu giá trị mới chưa có trong encoder, gán giá trị mặc định (vd: 0)
                    df[col] = 0

        # Đảm bảo tất cả các feature đều có mặt và đúng kiểu dữ liệu
        for col in expected_features:
            if col not in df.columns:
                df[col] = 0
            # Đảm bảo các cột dạng số là kiểu số
            if col not in encoders.keys():
                 df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)


        # Sắp xếp đúng thứ tự (Điều kiện bắt buộc cho dự đoán)
        df = df[expected_features]

        # Chuẩn hóa dữ liệu
        scaled = scaler.transform(df)

        # Dự đoán
        result = model.predict(scaled)[0]
        # Xác suất cho class 1 (Nợ xấu)
        prob = model.predict_proba(scaled)[0][1] 

        # Lấy Tên đầy đủ từ Tên file
        full_model_name = MODEL_FILES.get(model_file_name, "Không xác định")

        # Xác suất được duyệt là 1 - xác suất nợ xấu (prob)
        return jsonify({
            'approval': 'TỪ CHỐI ❌' if result == 1 else 'ĐƯỢC DUYỆT ✅',
            'probability': f'{(1-prob)*100:.2f}% (Tỷ lệ dự đoán được duyệt)',
            'model_used': full_model_name
        })

    except Exception as e:
        print(f"Lỗi trong quá trình dự đoán: {e}")
        return jsonify({'error': f'Lỗi server: {str(e)}'}), 500


if __name__ == '__main__':
    # Chạy trên cổng mặc định (5000)
    app.run(debug=True)