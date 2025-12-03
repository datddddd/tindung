import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, roc_curve, accuracy_score, f1_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import joblib
import os
import warnings
warnings.filterwarnings('ignore') # Tắt cảnh báo để output sạch hơn

# Đặt tên file đầu vào và đầu ra cho các thành phần
INPUT_DATA_FILE = "final_training_data.csv" # 👈 Tên file dữ liệu đã gộp
SCALER_FILE = "scaler.pkl"
ENCODERS_FILE = "encoders.pkl"
MODEL_RESULTS_FILE = "model_results.json"
MODEL_FILES = {
    "Logistic Regression": "model_lr.pkl",
    "Decision Tree": "model_dt.pkl",
    "Random Forest": "model_rf.pkl",
    "KNN": "model_knn.pkl"
}

print("--- Bắt đầu quy trình huấn luyện và lưu trữ mô hình ---")

# =================================================================
# ====== 1️⃣ Đọc dữ liệu đã xử lý từ file final_training_data.csv ======
# =================================================================

try:
    # Đọc dữ liệu đã gộp và xử lý từ bước trước
    data = pd.read_csv(INPUT_DATA_FILE)
    print(f"✅ Đã đọc dữ liệu huấn luyện từ file: {INPUT_DATA_FILE}. Kích thước: {data.shape}")

except FileNotFoundError:
    print(f"❌ Lỗi: Không tìm thấy file dữ liệu đã xử lý ({INPUT_DATA_FILE}). Vui lòng chạy code gộp dữ liệu trước.")
    exit()


# ====== 2️⃣ Tiền xử lý dữ liệu và Chuẩn hóa (Vẫn cần thiết cho Feature Engineering) ======
cols_to_use = [
    'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
    'CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'NAME_INCOME_TYPE',
    'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS',
    'CNT_FAM_MEMBERS', 'DAYS_EMPLOYED', 'FLAG_MOBIL', 'FLAG_EMAIL',
    'OCCUPATION_TYPE'
]
# Ta loại bỏ ID và chỉ giữ lại các cột đặc trưng và cột TARGET
# Lưu ý: Cột ID không được dùng làm đặc trưng huấn luyện
df = data[cols_to_use + ["TARGET"]].copy()

print("\n--- Tiến hành Tiền xử lý dữ liệu ---")

# 2.1. Xử lý giá trị thiếu (NaN)
# Các cột OCCUPATION_TYPE, CNT_CHILDREN, CNT_FAM_MEMBERS có thể có NaN
df['OCCUPATION_TYPE'].fillna('Unknown', inplace=True) 
df.dropna(inplace=True) 

# 2.2. Xử lý giá trị bất thường (Outliers/Invalid Values)
# DAYS_EMPLOYED có giá trị dương rất lớn (365243) tượng trưng cho 'Unemployed' (Không làm việc)
df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)
df['DAYS_EMPLOYED'].replace(365243, 0, inplace=True) # Gán 0 cho giá trị bất thường

# 2.3. Mã hóa cột phân loại (Categorical Encoding)
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# 💾 Lưu Label Encoders
joblib.dump(label_encoders, ENCODERS_FILE)
print(f"   => Đã lưu Encoders: {ENCODERS_FILE}")


X = df.drop("TARGET", axis=1)
y = df["TARGET"]

# 2.4. Chuẩn hóa (Scaling)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 💾 Lưu Scaler
joblib.dump(scaler, SCALER_FILE)
print(f"   => Đã lưu Scaler: {SCALER_FILE}")


# ====== 3️⃣ Chia dữ liệu ======
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ====== 4️⃣ Danh sách mô hình cần huấn luyện (4 mô hình) ======
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, solver='liblinear', class_weight='balanced', random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, criterion='entropy', class_weight='balanced', random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, criterion='entropy', class_weight='balanced', random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=10)
}

# ====== 5️⃣ Huấn luyện, đánh giá và LƯU mô hình ======
print("\n--- Kết quả huấn luyện các mô hình ---")
results_for_json = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Tính các chỉ số
    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Tính Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Bổ sung thông tin Entropy/Cấu trúc cho các mô hình Cây
    extra_info = ""
    if name in ["Decision Tree", "Random Forest"]:
        criterion = model.get_params().get('criterion', 'gini')
        
        if name == "Decision Tree":
            max_depth = model.tree_.max_depth
            n_leaves = model.tree_.n_leaves
            extra_info = f"Criterion: {criterion.capitalize()}, Max Depth: {max_depth}, N_Leaves: {n_leaves}"
        elif name == "Random Forest":
            avg_max_depth = np.mean([tree.tree_.max_depth for tree in model.estimators_])
            extra_info = f"Criterion: {criterion.capitalize()}, Avg Max Depth: {avg_max_depth:.2f}"
    else:
        extra_info = "Không áp dụng"
    
    # 💾 Lưu kết quả vào dictionary cho JSON
    results_for_json[name] = {
        "file": MODEL_FILES[name],
        "AUC": float(f"{auc:.4f}"),
        "Accuracy": float(f"{acc:.4f}"),
        "F1-Score": float(f"{f1:.4f}"),
        "CM": cm.tolist(), 
        "Info": extra_info
    }

    print(f"\n🔹 {name} - AUC: {auc:.4f}, Accuracy: {acc:.4f}, F1: {f1:.4f}")
    print("   ➡️ Ma trận Nhầm lẫn (Confusion Matrix):")
    cm_df = pd.DataFrame(cm, index=['Actual 0', 'Actual 1'], columns=['Predicted 0', 'Predicted 1'])
    print(cm_df)
    
    # Lưu mô hình
    model_file_path = MODEL_FILES[name]
    joblib.dump(model, model_file_path)
    print(f"   => Đã lưu: {model_file_path}")

# ====== 6️⃣ LƯU KẾT QUẢ VÀO FILE JSON ======
with open(MODEL_RESULTS_FILE, 'w') as f:
    json.dump(results_for_json, f, indent=4)
print(f"\n🎉 Đã lưu kết quả đánh giá vào: {MODEL_RESULTS_FILE}")

# ====== 7️⃣ Bảng tổng hợp (chỉ in ra) ======
results_df = pd.DataFrame.from_dict(results_for_json, orient='index', columns=["file", "AUC", "Accuracy", "F1-Score", "CM", "Info"])
results_df = results_df.sort_values("AUC", ascending=False)
results_df = results_df.drop(columns=['CM'])
print("\n--- 📊 BẢNG SO SÁNH CUỐI CÙNG ---")
print(results_df)

print("\n--- Quy trình hoàn tất. Tất cả 4 mô hình đã sẵn sàng cho app.py ---")