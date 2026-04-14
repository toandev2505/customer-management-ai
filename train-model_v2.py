import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load dữ liệu cũ của bạn
df = pd.read_csv('lead_scoring_train_v2.csv')

# 2. Tiền xử lý: Chuyển hết diff sang số dương (vì Java của bạn dùng Math.abs)
df['price_diff'] = df['price_diff'].abs()
df['area_diff'] = df['area_diff'].abs()

# 3. Bổ sung thêm dữ liệu "Khớp hoàn hảo" để AI học
perfect_matches = pd.DataFrame([
    {'price_diff': 0.0, 'area_diff': 0.0, 'ward_match': 1, 'is_potential': 1},
    {'price_diff': 0.01, 'area_diff': 0.01, 'ward_match': 1, 'is_potential': 1},
    {'price_diff': 0.02, 'area_diff': 0.05, 'ward_match': 1, 'is_potential': 1}
] * 20) # Nhân bản lên 20 lần để tăng trọng số

df = pd.concat([df, perfect_matches], ignore_index=True)

# 4. Huấn luyện
X = df[['price_diff', 'area_diff', 'ward_match']]
y = df['is_potential']

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 5. Lưu model mới
joblib.dump(model, 'lead_model_v3.pkl')
print("Đã luyện lại AI thành công với dữ liệu khớp tuyệt đối!")