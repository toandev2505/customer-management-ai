import pandas as pd
import numpy as np

def generate_realistic_data(df, num_samples=2000):
    data = []
    for _ in range(num_samples):
        product = df.sample(1).iloc[0]
        
        # Tạo dữ liệu dựa trên logic cơ bản
        if np.random.rand() > 0.5:
            # Nhóm tiềm năng: sai số thấp
            price_diff = np.random.uniform(-0.1, 0.05) 
            area_diff = np.random.uniform(-0.05, 0.2)
            ward_match = 1
            label = 1
        else:
            # Nhóm không tiềm năng: sai số cao
            price_diff = np.random.uniform(0.2, 1.0)
            area_diff = np.random.uniform(-0.5, -0.2)
            ward_match = 0
            label = 0

        # --- BƯỚC QUAN TRỌNG: THÊM NHIỄU (NOISE) ---
        # Đảo ngược nhãn của 8% dữ liệu để tạo ra các trường hợp "ngoại lệ"
        if np.random.rand() < 0.08:
            label = 1 - label 

        data.append([price_diff, area_diff, ward_match, label])
    
    return pd.DataFrame(data, columns=['price_diff', 'area_diff', 'ward_match', 'is_potential'])

# Chạy lại và lưu file
df_kaggle = pd.read_csv('csvdata.csv') # File bạn tải từ Kaggle
df_realistic = generate_realistic_data(df_kaggle, 2000)
df_realistic.to_csv('lead_scoring_train_v2.csv', index=False)