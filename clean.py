import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 1. ĐỊNH NGHĨA FILE ĐẦU VÀO VÀ ĐẦU RA
APP_FILE = 'application_record.csv'
CREDIT_FILE = 'credit_record.csv'
FINAL_MERGED_FILE = 'final_training_data.csv'

print("--- Bắt đầu quy trình gộp dữ liệu và tạo biến mục tiêu (Target) ---")

# =================================================================
# 2. XỬ LÝ FILE CREDIT_RECORD.CSV (TẠO BIẾN MỤC TIÊU/TARGET)
# =================================================================

print(f"1️⃣ Đọc dữ liệu lịch sử tín dụng từ file: {CREDIT_FILE}")
df_credit = pd.read_csv(CREDIT_FILE)

# Định nghĩa các trạng thái thanh toán được coi là "Nợ Xấu" (Bad Status)
# Theo thông thường:
# 'C'/'X': Đã đóng/Không có khoản vay (Tốt)
# '0': Không quá hạn/quá hạn < 30 ngày (Tốt)
# '1': Quá hạn 30-59 ngày (Rủi ro Trung bình)
# '2','3','4','5': Quá hạn >= 60 ngày hoặc Nợ xấu (Rủi ro Cao/Xấu)

# Ta sẽ gán nhãn Nợ Xấu (Target = 1) cho những khách hàng từng đạt trạng thái '2' trở lên.
# Nếu một khách hàng từng bị '2', '3', '4', hoặc '5' => TARGET = 1 (Nợ Xấu)

# Định nghĩa hàm ánh xạ: 1 = Rủi ro cao, 0 = Rủi ro thấp
def classify_risk(status):
    # Trạng thái rủi ro cao: 2 (60-89), 3 (90-119), 4 (120-149), 5 (>150)
    if status in ['2', '3', '4', '5']:
        return 1
    # Trạng thái rủi ro thấp/Tốt: C, X, 0, 1
    else:
        return 0

# Áp dụng hàm để tạo cột RISK_STATUS tạm thời
df_credit['RISK_STATUS'] = df_credit['STATUS'].apply(classify_risk)

# Tìm ID của những khách hàng TỪNG CÓ RISK_STATUS = 1 (Nợ Xấu)
# Nhóm theo ID và lấy giá trị lớn nhất (Max=1 nếu đã từng có 1, Max=0 nếu chỉ toàn 0)
# Đây chính là biến TARGET (Biến Mục tiêu)
target_df = df_credit.groupby('ID')['RISK_STATUS'].max().reset_index()
target_df.rename(columns={'RISK_STATUS': 'TARGET'}, inplace=True)

# Lấy số lượng khách hàng Nợ Xấu (Target = 1)
bad_count = target_df['TARGET'].sum()
print(f"   => Đã tạo {target_df.shape[0]} nhãn TARGET.")
print(f"   => Số lượng khách hàng được gán nhãn Nợ Xấu (TARGET=1): {bad_count}")

# =================================================================
# 3. GỘP DỮ LIỆU APPLICATION VÀ TARGET
# =================================================================

print(f"2️⃣ Đọc dữ liệu ứng viên từ file: {APP_FILE}")
df_app = pd.read_csv(APP_FILE)

# Gộp (merge) hai DataFrame lại với nhau bằng cột 'ID'
# Ta sử dụng Left Join để giữ lại tất cả các ứng viên trong df_app
print("3️⃣ Thực hiện gộp dữ liệu (Left Join) theo ID...")
df_final = pd.merge(df_app, target_df, on='ID', how='left')

# Xử lý các ID có trong application_record.csv nhưng KHÔNG có trong credit_record.csv
# Những ID này sẽ có TARGET là NaN sau phép gộp.
# Ta giả định những khách hàng này là những ứng viên mới, chưa có lịch sử,
# hoặc bị loại trong quá trình xử lý: TA BỎ QUA HOẶC XÓA (Tùy chiến lược)
# Trong bài toán này, ta sẽ loại bỏ những ID này (chưa có thông tin tín dụng)
df_final.dropna(subset=['TARGET'], inplace=True)

# Chuyển cột TARGET về kiểu số nguyên (Integer)
df_final['TARGET'] = df_final['TARGET'].astype(int)

# =================================================================
# 4. KIỂM TRA VÀ LƯU KẾT QUẢ
# =================================================================

# Kiểm tra tỉ lệ mất cân bằng (Imbalance Check)
target_percentage = df_final['TARGET'].value_counts(normalize=True) * 100
print("\n4️⃣ Kiểm tra tỉ lệ Nợ Xấu/Nợ Tốt trong tập dữ liệu cuối cùng:")
print(target_percentage)
print(f"   => Kích thước dữ liệu cuối cùng: {df_final.shape}")

# Lưu tập dữ liệu đã gộp
df_final.to_csv(FINAL_MERGED_FILE, index=False)
print(f"\n✅ HOÀN TẤT. Tập dữ liệu đã gộp được lưu thành công tại: {FINAL_MERGED_FILE}")